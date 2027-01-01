"""Mistral 5 Nano (mistral_large5), text model and resident MTP draft head.

Based on mlx-lm #2203 (DeltaProduct via the gated-delta kernel) and
jundot/omlx#6567 (checkpoint layout and float32 mixing). The vision encoder
stays on disk. A block reads and writes several residual streams around
each mixer and FFN. The mixer is DeltaProduct (M) or indexed multi-query
attention (*). The optional FFN is dense (-) or a latent MoE (E) that
routes on the block input, so expert reads can overlap the mixer.
"""

from __future__ import annotations

import math
import os
import re
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

try:  # mlx-lm #2082 moved the shared layers out of models
    from mlx_lm.layers import moe, recurrent as delta
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
except ModuleNotFoundError:  # mlx-lm 0.32.1 and 0.32.2
    from mlx_lm.models import gated_delta as delta, switch_layers as moe
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from .pipeline_adapters import StandardMoEAdapter, VlmTextModel
from .stindex import read_config

F32 = mx.float32
MTP_PREFIX = "language_model.mtp."
# Overlap the mixer and shared expert with SSD reads in both decode paths.
DURING_READS = os.environ.get("STREAMLX_M5_DURING_READS", "1") != "0"
# The indexer scores a pass of query rows at a time, at most this many
# (head, row, key) float32 values (64 MiB): all 4096 rows of a chunk at 32K of
# context at once would be 2 GiB.
_SCORES = 2**24


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "mistral_large5"
    vocab_size: int = 262144
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = ""
    index_topk_pattern: list = field(default_factory=list)
    activation_tanh_clamp_scale: float = 16.0
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    unemb_logits_in_fp32: bool = True
    mtp_config: dict | None = None

    def norm(self):
        return nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)

    def __post_init__(self):
        # a block: its mixer (M or *), then at most one FFN (- or E)
        pattern = self.hybrid_layer_pattern
        self.blocks = re.findall(r"[M*][-E]?", pattern)
        if not self.blocks or "".join(self.blocks) != pattern:
            raise ValueError(f"Mistral 5: hybrid_layer_pattern {pattern!r}")
        self.num_hidden_layers = len(self.blocks)
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim
        modes = self.index_topk_pattern or ["F"] * len(self.blocks)
        if self.index_topk and any(b[0] == "*" and m != "F"
                                   for b, m in zip(self.blocks, modes)):
            raise NotImplementedError(
                "Mistral 5: attention blocks that share or skip the indexer")
        if self.linear_num_key_heads != self.linear_num_value_heads:
            raise NotImplementedError(
                "Mistral 5: fewer linear-attention key heads than value heads")


# -- the residual streams -----------------------------------------------------
def _sig(x):
    return mx.sigmoid(x.astype(F32))


@partial(mx.compile, shapeless=True)
def _read(streams, logit, weight, eps):
    mix = (streams.astype(F32) * _sig(logit)[:, None]).sum(axis=-2)
    return mx.fast.rms_norm(mix.astype(streams.dtype), weight, eps)


@partial(mx.compile, shapeless=True)
def _write(streams, update, write_logit, retention_logit, max_forget):
    keep = 1.0 - max_forget * _sig(-retention_logit)
    write = 2.0 * _sig(write_logit)
    out = (streams.astype(F32) * keep[:, None]
           + update.astype(F32)[..., None, :] * write[:, None])
    return out.astype(streams.dtype)


class StreamRead(nn.Module):
    """A read of the residual streams: their mix, normed by `norm`."""

    def __init__(self, n: int):
        super().__init__()
        self.read_logit = mx.zeros((n,), dtype=F32)

    def read(self, streams, norm):
        return _read(streams, self.read_logit, norm.weight, norm.eps)


class StreamLink(StreamRead):
    """A block half's link to the streams: its read and its write."""

    def __init__(self, n: int, max_forget: float):
        super().__init__(n)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((n,), dtype=F32)
        self.retention_logit = mx.zeros((n,), dtype=F32)

    def write(self, streams, update):
        return _write(streams, update, self.write_logit, self.retention_logit,
                      self.max_forget)


# -- feed-forward -------------------------------------------------------------
@partial(mx.compile, shapeless=True)
def _clamped_relu2(x, limit):
    c = mx.maximum((limit * mx.tanh(x.astype(F32) / limit)).astype(x.dtype), 0)
    return c * c


class FFN(nn.Module):
    """The same ungated w1, activation and w2 for dense and routed experts."""

    def __init__(self, dims, hidden, limit, *, experts=None):
        super().__init__()
        linear = (nn.Linear if experts is None
                  else partial(moe.SwitchLinear, num_experts=experts))
        self.w1 = linear(dims, hidden, bias=False)
        self.w2 = linear(hidden, dims, bias=False)
        self.activation = partial(_clamped_relu2, limit=float(limit))

    def __call__(self, x, indices=None):
        if indices is None:
            return self.w2(self.activation(self.w1(x)))
        x = mx.expand_dims(x, (-2, -3))
        srt = indices.size >= 64              # mlx-lm's sorting threshold
        idx, inv = indices, None
        if srt:
            x, idx, inv = moe._gather_sort(x, indices)
        y = self.w1(x, idx, sorted_indices=srt)
        y = self.w2(self.activation(y), idx, sorted_indices=srt)
        if srt:
            y = moe._scatter_unsort(y, inv, indices.shape)
        return y.squeeze(-2)


class LatentMoE(nn.Module):
    """The shared expert on the block's FFN input; the routed experts in the
    latent space on the shortcut, its own read of the block's input (of the
    residual streams; `streams=False`: of one residual, the draft head's)."""

    def __init__(self, a: ModelArgs, streams: bool = True):
        super().__init__()
        self.top_k = a.num_experts_per_tok
        self.scale = float(a.routed_scaling_factor)
        self.sigmoid = a.scoring_func == "sigmoid"
        self.renorm = a.norm_topk_prob
        self.bias_on_logits = a.router_bias_space == "logit"
        if streams:
            self.shortcut_wide_residual = StreamRead(a.num_residual_streams)
        self.shortcut_norm = a.norm()
        self.gate = nn.Linear(a.hidden_size, a.n_routed_experts, bias=False)
        if a.use_load_balancing_bias:
            self.router_biases = mx.zeros((a.n_routed_experts,), dtype=F32)
        self.routed_expert_down_proj = nn.Linear(a.hidden_size,
                                                 a.moe_latent_size, bias=False)
        self.routed_expert_norm = nn.RMSNorm(a.moe_latent_size,
                                             eps=a.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(a.moe_latent_size,
                                               a.hidden_size, bias=False)
        self.switch_mlp = FFN(a.moe_latent_size, a.moe_intermediate_size,
                              a.activation_tanh_clamp_scale, experts=a.n_routed_experts)
        self.shared_experts = FFN(a.hidden_size,
                                  a.moe_intermediate_size * a.n_shared_experts,
                                  a.activation_tanh_clamp_scale)

    def shortcut(self, streams):
        return self.shortcut_wide_residual.read(streams, self.shortcut_norm)

    def route(self, x):
        """(expert ids, weights): the top k by score (plus the balancing
        bias, on the score or the logit); weights the scores, renormed."""
        logits = self.gate(x).astype(F32)
        p = mx.sigmoid(logits) if self.sigmoid else mx.softmax(logits, axis=-1)
        key = p
        if "router_biases" in self:
            key = (logits if self.bias_on_logits else p) + self.router_biases
        k = self.top_k
        inds = mx.argpartition(-key, kth=k - 1, axis=-1)[..., :k]
        w = mx.take_along_axis(p, inds, axis=-1)
        if self.renorm:
            w = w / (w.sum(axis=-1, keepdims=True) + 1e-20)
        return inds, w * self.scale

    def __call__(self, x, shortcut):
        inds, w = self.route(shortcut)
        pool = getattr(self.switch_mlp, "pool", None)
        shared = None
        if DURING_READS and pool is not None and x.shape[-2] == 1:
            # The router reads the shortcut, so it can run before x is ready.
            shared = self.shared_experts(x)
            pool.during_reads = (shared,)
        return self.experts(x, shortcut, inds, w, shared)

    def experts(self, x, shortcut, inds, w, shared=None):
        """The block's output once its routing (route()) is known: the
        pipeline's split computes it with a stream's own experts. `shared`:
        the shared expert's output on x, when computed ahead."""
        y = self.switch_mlp(self.routed_expert_down_proj(shortcut), inds)
        y = (y * w[..., None].astype(y.dtype)).sum(axis=-2)
        y = self.routed_expert_up_proj(self.routed_expert_norm(y))
        return y + (self.shared_experts(x) if shared is None else shared)


# -- Gated DeltaProduct linear attention --------------------------------------
@partial(mx.compile, shapeless=True)
def _gated_norm(y, gate, weight, heads, dv, eps):
    """rms_norm(y * silu(gate)) a head, times weight (Mamba2's order)."""
    z = y.astype(F32) * nn.silu(gate.astype(F32))
    z = mx.fast.rms_norm(mx.unflatten(z, -1, (heads, dv)), None, eps)
    return (mx.flatten(z, -2) * weight.astype(F32)).astype(gate.dtype)


def _delta_product(q, k, v, g, beta, state):
    """q [B, T, h, dk], k [B, T, h, r, dk], v [B, T, h, r, dv], g [B, T, h],
    beta [B, T, h, r] -> (y [B, T, h, dv], state [B, h, dv, dk]), float32:
    each of a token's r updates a step of mlx-lm's gated-delta recurrence,
    the decay on its first step (1 on the others), its query on its last
    (zeros on the others, whose reads are dropped)."""
    b, t, h, r, dk = k.shape
    dv = v.shape[-1]
    q, k = delta.normalize_qk(q.astype(F32), k.astype(F32),
                              inv_scale=dk**-0.5, eps=1e-6)
    n = t * r
    k = k.swapaxes(2, 3).reshape(b, n, h, dk)
    v = v.astype(F32).swapaxes(2, 3).reshape(b, n, h, dv)
    beta = beta.swapaxes(2, 3).reshape(b, n, h)
    g = mx.concatenate([g[:, :, None], mx.ones((b, t, r - 1, h), F32)],
                       axis=2).reshape(b, n, h)
    q = mx.concatenate([mx.zeros((b, t, r - 1, h, dk), F32), q[:, :, None]],
                       axis=2).reshape(b, n, h, dk)
    if state is None:
        state = mx.zeros((b, h, dv, dk), F32)
    run = (delta.gated_delta_kernel if mx.default_device() == mx.gpu
           else delta.gated_delta_ops)
    y, state = run(q, k, v, g, beta, state)
    return y.reshape(b, t, r, h, dv)[:, :, -1], state


class GDPAttention(nn.Module):
    """Gated DeltaProduct linear attention. As stored: q, k, v and the output
    gate in one projection, the decay logits then the update strengths in
    another, keys and values head-major (a head's r updates together)."""

    def __init__(self, a: ModelArgs):
        super().__init__()
        self.h = h = a.linear_num_value_heads
        self.dk, self.dv = a.linear_key_head_dim, a.linear_value_head_dim
        self.r = r = a.linear_num_householder
        self.kernel = a.linear_conv_kernel_dim
        self.lower = a.linear_decay_lower_bound
        self.eps = a.rms_norm_eps
        self.n_q, self.n_k = h * self.dk, h * r * self.dk
        self.n_conv = self.n_q + self.n_k + h * r * self.dv
        self.wqkv_gate = nn.Linear(a.hidden_size, self.n_conv + h * self.dv,
                                   bias=False)
        self.w_decay_beta = nn.Linear(a.hidden_size, h * (1 + r), bias=False)
        self.conv1d = nn.Conv1d(self.n_conv, self.n_conv, self.kernel,
                                groups=self.n_conv, bias=False)
        self.A_log = mx.zeros((h,), dtype=F32)
        self.dt_bias = mx.zeros((h,), dtype=F32)
        # (only its weight: the gated norm is _gated_norm)
        self.o_norm = nn.RMSNorm(h * self.dv, eps=a.rms_norm_eps)
        self.o_proj = nn.Linear(h * self.dv, a.hidden_size, bias=False)

    def __call__(self, x, mask=None, cache=None):
        b, t, _ = x.shape
        h, r, dk, dv = self.h, self.r, self.dk, self.dv
        zg = self.wqkv_gate(x)
        z, gate = zg[..., :self.n_conv], zg[..., self.n_conv:]
        db = self.w_decay_beta(x)
        if mask is not None:
            z = mx.where(mask[..., None], z, 0)
        conv = None if cache is None else cache[0]
        if conv is None:
            conv = mx.zeros((b, self.kernel - 1, self.n_conv), dtype=z.dtype)
        z = mx.concatenate([conv, z], axis=1)
        if cache is not None:   # a copy: a slice would keep all of z alive
            cache[0] = mx.contiguous(z[:, 1 - self.kernel:])
        z = nn.silu(self.conv1d(z))
        q = z[..., :self.n_q].reshape(b, t, h, dk)
        k = z[..., self.n_q:self.n_q + self.n_k].reshape(b, t, h, r, dk)
        v = z[..., self.n_q + self.n_k:].reshape(b, t, h, r, dv)
        g = delta.compute_g(self.A_log, db[..., :h], self.dt_bias)
        if self.lower is not None:
            g = mx.maximum(g, math.exp(self.lower))
        beta = mx.sigmoid(db[..., h:].astype(F32)).reshape(b, t, h, r)
        if mask is not None:          # padding: no decay, no update
            g = mx.where(mask[..., None], g, 1.0)
            beta = mx.where(mask[..., None, None], beta, 0.0)
        y, state = _delta_product(q, k, v, g, beta,
                                  None if cache is None else cache[1])
        if cache is not None:
            cache[1] = state
            cache.advance(t)
        y = _gated_norm(y.reshape(b, t, h * dv), gate, self.o_norm.weight, h,
                        dv, self.eps)
        return self.o_proj(y)


# -- sparse multi-query attention ---------------------------------------------
def _causal(lo: int, hi: int, offset: int, s: int):
    """Rows lo..hi of a causal mask over s keys whose first query row sits
    at position `offset`."""
    return mx.arange(s)[None] <= (offset + mx.arange(lo, hi))[:, None]


class Indexer(nn.Module):
    """The keys each query's attention takes, once there are more than
    index_topk: those its heads score highest (relu(q.k) weighted a head)."""

    def __init__(self, a: ModelArgs):
        super().__init__()
        self.heads, self.dim, self.topk = (a.index_n_heads, a.index_head_dim,
                                           a.index_topk)
        self.scale = (a.index_n_heads * a.index_head_dim) ** -0.5
        self.q_input_norm = nn.LayerNorm(a.hidden_size, eps=a.indexer_norm_eps)
        self.wq_b = nn.Linear(a.hidden_size, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(a.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=a.indexer_norm_eps)
        self.weights_proj = nn.Linear(a.hidden_size, self.heads, bias=False)

    def keys(self, x, cache=None):
        k = self.k_norm(self.wk(x))[:, None]
        if cache is not None:             # indexer stores keys only
            k, _ = cache.update_and_fetch(k, k[..., :0])
        return k

    def __call__(self, x, cache=None):
        """Return the top key positions once the context exceeds topk."""
        b, t, _ = x.shape
        k = self.keys(x, cache)
        s = k.shape[2]
        if s <= self.topk:
            return None
        q = self.wq_b(self.q_input_norm(x)).reshape(b, t, self.heads, self.dim)
        q = q.swapaxes(1, 2).astype(F32)
        w = (self.weights_proj(x).astype(F32) * self.scale).swapaxes(1, 2)
        kt = k.astype(F32).swapaxes(-1, -2)
        rows = max(1, _SCORES // (self.heads * s))
        picks = []
        for lo in range(0, t, rows):
            hi = min(t, lo + rows)
            sc = mx.maximum(q[:, :, lo:hi] @ kt, 0)
            sc = (sc * w[:, :, lo:hi, None]).sum(axis=1, keepdims=True)
            if t > 1:
                sc = mx.where(_causal(lo, hi, s - t, s), sc, -mx.inf)
            picks.append(mx.argpartition(sc, kth=-self.topk, axis=-1)
                         [..., -self.topk:])
            if hi < t:
                mx.eval(picks[-1])        # one pass's scores at a time
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=2)


class Attention(nn.Module):
    """NoPE multi-query attention (q, k, v in one projection, as stored),
    over the keys its indexer picks once the context outgrows index_topk."""

    def __init__(self, a: ModelArgs):
        super().__init__()
        self.heads = a.num_attention_heads
        self.kv_heads = a.num_key_value_heads
        self.dim, self.vdim = a.head_dim, a.v_head_dim
        self.scale = a.head_dim**-0.5
        self.n_q, self.n_k = self.heads * self.dim, self.kv_heads * self.dim
        self.qkv_proj = nn.Linear(
            a.hidden_size, self.n_q + self.n_k + self.kv_heads * self.vdim,
            bias=False)
        self.o_proj = nn.Linear(self.heads * self.vdim, a.hidden_size,
                                bias=False)
        self.indexer = Indexer(a) if a.index_topk else None

    def project(self, x):
        """x's queries, keys and values, heads first."""
        b, t, _ = x.shape
        q, k, v = mx.split(self.qkv_proj(x), [self.n_q, self.n_q + self.n_k],
                           axis=-1)
        return (q.reshape(b, t, self.heads, self.dim).swapaxes(1, 2),
                k.reshape(b, t, self.kv_heads, self.dim).swapaxes(1, 2),
                v.reshape(b, t, self.kv_heads, self.vdim).swapaxes(1, 2))

    def __call__(self, x, mask=None, cache=None, *, cache_only=False):
        b, t, _ = x.shape
        q, k, v = self.project(x)
        kv, ix = (cache[0], cache[1]) if isinstance(cache, CacheList) else (cache, None)
        if kv is not None:
            k, v = kv.update_and_fetch(k, v)
        if cache_only:  # Committed draft context needs just the cached projections.
            if ix is not None:
                self.indexer.keys(x, ix)
            return
        top = None if self.indexer is None else self.indexer(x, ix)
        sdpa = mx.fast.scaled_dot_product_attention
        if top is None:
            out = sdpa(q, k, v, scale=self.scale, mask=mask)
        elif t == 1:
            at = top[:, :, 0, :, None]
            out = sdpa(q, mx.take_along_axis(k, at, axis=2),
                       mx.take_along_axis(v, at, axis=2), scale=self.scale)
        else:
            s = k.shape[2]
            sel = mx.put_along_axis(mx.zeros((b, 1, t, s), mx.bool_), top,
                                    mx.array(True), axis=-1)
            out = sdpa(q, k, v, scale=self.scale,
                       mask=sel & _causal(0, t, s - t, s))
        return self.o_proj(out.swapaxes(1, 2).reshape(b, t, -1))


# -- the model ----------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, a: ModelArgs, spec: str):
        super().__init__()
        self.is_linear = spec[0] == "M"
        n, forget = a.num_residual_streams, a.wide_residual_max_forget
        self.input_layernorm = a.norm()
        self.attention_wide_residual = StreamLink(n, forget)
        self.self_attn = GDPAttention(a) if self.is_linear else Attention(a)
        if spec[1:]:
            self.post_attention_layernorm = a.norm()
            self.ffn_wide_residual = StreamLink(n, forget)
            self.mlp = (LatentMoE(a) if spec[1] == "E" else
                        FFN(a.hidden_size, a.intermediate_size,
                            a.activation_tanh_clamp_scale))

    def __call__(self, streams, mask=None, cache=None):
        return self.ffn(*self.mix(streams, mask, cache))

    def mix(self, streams, mask=None, cache=None):
        """The block up to its FFN: (the streams after the mixer's write,
        the FFN's input, the MoE's shortcut). The pipeline's split routes
        the shortcut, then computes ffn() with a stream's own experts."""
        mlp = self.get("mlp")
        x = self.attention_wide_residual.read(streams, self.input_layernorm)
        # the MoE's shortcut reads the streams the mixer was given
        short = mlp.shortcut(streams) if isinstance(mlp, LatentMoE) else None
        streams = self.attention_wide_residual.write(
            streams, self.self_attn(x, mask=mask, cache=cache))
        if mlp is not None:
            x = self.ffn_wide_residual.read(streams,
                                            self.post_attention_layernorm)
        return streams, x, short

    def ffn(self, streams, x, short, routed=None, shared=None):
        """The FFN's write (a MoE's routing, route()'s, given or computed;
        with it, the shared expert's output if computed ahead)."""
        if "mlp" not in self:
            return streams
        if short is None:
            y = self.mlp(x)
        elif routed is None:
            y = self.mlp(x, short)
        else:
            y = self.mlp.experts(x, short, *routed, shared)
        return self.ffn_wide_residual.write(streams, y)


def _make_cache(layers):
    """The trunk and MTP head each keep a separate cache for indexer keys."""
    return [ArraysCache(size=2) if isinstance(layer.self_attn, GDPAttention)
            else KVCache() if layer.self_attn.indexer is None
            else CacheList(KVCache(), KVCache()) for layer in layers]


def _attention_mask(h, cache):
    return create_attention_mask(h, cache[0] if isinstance(cache, CacheList) else cache)


class TextModel(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.streams = a.num_residual_streams
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [Block(a, spec) for spec in a.blocks]
        self.wide_residual_readout = StreamRead(a.num_residual_streams)
        self.norm = a.norm()
        kinds = [layer.is_linear for layer in self.layers]
        self.fa_idx = kinds.index(False) if False in kinds else None
        self.ssm_idx = kinds.index(True) if True in kinds else None

    def __call__(self, inputs, cache=None):
        h = self.embed_tokens(inputs)
        cache = cache or [None] * len(self.layers)
        fa_mask, ssm_mask = self.masks(h, cache)
        streams = self.widen(h)
        for layer, c in zip(self.layers, cache):
            streams = layer(streams, ssm_mask if layer.is_linear else fa_mask,
                            c)
        return self.readout(streams)

    def masks(self, h, cache):
        """(the attention blocks' mask, the DeltaProduct blocks') for the
        embeddings h [B, T, D] and the per-block cache list."""
        fa = None if self.fa_idx is None else cache[self.fa_idx]
        return (_attention_mask(h, fa),
                None if self.ssm_idx is None
                else create_ssm_mask(h, cache[self.ssm_idx]))

    def widen(self, h):
        """The residual streams of embeddings h: num_residual_streams
        copies."""
        return mx.broadcast_to(h[:, :, None],
                               (*h.shape[:2], self.streams, h.shape[-1]))

    def readout(self, streams):
        """The normalized hidden state shared by the output and draft heads."""
        return self.wide_residual_readout.read(streams, self.norm)


class LanguageModel(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.args = a
        self.model = TextModel(a)
        if not a.tie_word_embeddings:
            self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return _make_cache(self.layers)

    def __call__(self, inputs, cache=None, **_kw):
        h = self.model(inputs, cache)
        return SimpleNamespace(logits=self.project(h), hidden_states=h)

    def project(self, h):
        """The logits of the model's output h (float32 if the checkpoint
        says so)."""
        if self.args.unemb_logits_in_fp32:
            h = h.astype(F32)
        return (self.lm_head(h) if "lm_head" in self
                else self.model.embed_tokens.as_linear(h))


class Mistral5Text(VlmTextModel):
    """The language model as an mlx-lm-shaped text model, its parameters at
    the checkpoint's `language_model.` paths."""

    def __init__(self, a: ModelArgs):
        super().__init__(LanguageModel(a), a.model_type, a,
                         ("hidden_size", "num_hidden_layers", "vocab_size",
                          "num_experts_per_tok", "n_routed_experts"))


class Mistral5Adapter(StandardMoEAdapter):
    """Split each block at routing. All cache writes occur in begin()."""

    def __init__(self, model, drafter=None):
        lm = model.language_model
        self.model, self.lm, self.inner = model, lm, lm.model
        self.layers = list(self.inner.layers)
        self.embed_tokens = self.inner.embed_tokens
        self.drafter = drafter
        self.admit_drafts = getattr(drafter, "admit", False)
        self.adaptive_chain = getattr(drafter, "adaptive_chain", False)
        # A change in the chain length changes which exploration samples
        # the gate excludes. Give the on probe its full window.
        self.full_draft_probe = bool(self.admit_drafts or self.adaptive_chain
                                     or getattr(drafter, "lazy_min", 0)
                                     or getattr(drafter, "vocab", None))
        self.tap_layers, self.taps = (), frozenset()

    def prep(self, tok: int, offset: int):
        ids = mx.array([[tok]])
        return ids, self.inner.widen(self.embed_tokens(ids)), None

    def masks(self, h, cache):
        return self.inner.masks(h[:, :, 0], cache)

    def logits(self, h):
        return self.lm.project(self.inner.readout(h))

    def draft_hidden(self, h, pos):
        return self.inner.readout(h)

    def begin(self, l, h, ids, ctx, cache, pos):
        layer = self.layers[l]
        streams, x, short = layer.mix(h, ctx[1] if layer.is_linear else ctx[0],
                                      cache[l])
        routed = None if short is None else layer.mlp.route(short)
        shared = (layer.mlp.shared_experts(x)
                  if routed is not None and DURING_READS else None)
        return SimpleNamespace(
            h=streams, x=x, short=short, routed=routed,
            shared=shared, during_reads=None if shared is None else (shared,),
            inds=mx.zeros((0,), mx.uint32) if routed is None else routed[0])

    def finish(self, l, st):
        return self.layers[l].ffn(st.h, st.x, st.short, st.routed, st.shared)

    def forward_taps(self, ids, cache):
        """The model's forward, and with a draft head its output before the
        logits at every position (the head's context)."""
        out = self.model.forward(ids, cache)
        return out.logits, (None if self.drafter is None else out.hidden_states)


# -- multi-token prediction -------------------------------------------------
class MTPBlock(nn.Module):
    """Single residual stream with optional routing on the block input."""

    def __init__(self, a: ModelArgs, cfg: dict):
        super().__init__()
        self.input_layernorm = a.norm()
        self.self_attn = Attention(a)
        self.post_attention_layernorm = a.norm()
        self.shortcut_moe = bool(cfg.get("shortcut_moe"))
        self.mlp = (LatentMoE(a, streams=False) if cfg.get("is_moe", True)
                    else FFN(a.hidden_size, a.intermediate_size,
                             a.activation_tanh_clamp_scale))

    def __call__(self, x, mask, cache):
        r = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = self.post_attention_layernorm(r)
        if isinstance(self.mlp, LatentMoE):
            short = self.mlp.shortcut_norm(x) if self.shortcut_moe else h
            return r + self.mlp(h, short)
        return r + self.mlp(h)


class MTPHead(nn.Module):
    """The head's parameters at the checkpoint's paths under
    `language_model.mtp.`; the embedding and lm_head are the model's."""

    def __init__(self, a: ModelArgs, cfg: dict):
        super().__init__()
        self.depth = int(cfg.get("depth") or 1)
        if cfg.get("norm_strategy", "megatron") == "megatron":
            self.norm_e = a.norm()
            self.norm_h = a.norm()
        self.eagle_linear = nn.Linear(2 * a.hidden_size, a.hidden_size,
                                      bias=False)
        dsa = cfg.get("dsa") or {}
        b = replace(a, index_topk=dsa.get("topk"),
                    index_n_heads=dsa.get("n_heads", a.index_n_heads),
                    index_head_dim=dsa.get("head_dim", a.index_head_dim),
                    indexer_norm_eps=dsa.get("norm_eps", a.indexer_norm_eps))
        self.layers = [MTPBlock(b, cfg)
                       for _ in range(int(cfg.get("n_layers") or 1))]
        self.norm = a.norm()

    def make_cache(self):
        return _make_cache(self.layers)

    def __call__(self, e, h, cache, *, cache_only=False):
        """Pair the next token's embedding with the preceding hidden state."""
        if "norm_e" in self:
            e, h = self.norm_e(e), self.norm_h(h)
        x = self.eagle_linear(mx.concatenate([e, h], axis=-1))
        mask = _attention_mask(x, cache[0])
        for layer, c in zip(self.layers, cache):
            # Earlier blocks must still provide the next block's input.
            if cache_only and layer is self.layers[-1]:
                layer.self_attn(layer.input_layernorm(x), cache=c, cache_only=True)
                return
            x = layer(x, mask, c)
        return self.norm(x)


class DraftVocabulary:
    """Score selected rows of the shared output layer for drafts only.

    With ranking, screen the tail using a small 2-bit projection on
    alternate hidden channels. Score the prefix and candidates with the
    checkpoint weights. Without ranking, use the prefix and recent IDs.
    Both change draft confidence. Verification always uses lm.project.
    """

    def __init__(self, lm, limit: int, *, ranked: bool = False):
        self.lm = lm
        self.limit = limit
        self.recent = deque(maxlen=256)
        self.screen = self._pack(lm.lm_head) if ranked else None
        # Keep common punctuation and short words even if the reduced
        # projection underrates them. Rank only the disjoint tail.
        self.prefix = limit
        if ranked:
            self.prefix = 4096 if lm.lm_head.weight.shape[0] >= 4096 + limit else 0

    @staticmethod
    def _pack(head):
        # Bound temporary storage at load. Only the small packed matrix
        # survives, before the session budgets memory for expert slots.
        chunks = []
        for i in range(0, head.weight.shape[0], 16384):
            part = slice(i, i + 16384)
            w = head.weight[part]
            if isinstance(head, nn.QuantizedLinear):
                bias = head.get("biases")
                w = mx.dequantize(
                    w, scales=head.scales[part],
                    biases=None if bias is None else bias[part],
                    group_size=head.group_size, bits=head.bits, mode=head.mode)
            packed = mx.quantize(w[:, ::2], group_size=64, bits=2)
            mx.eval(packed)
            chunks.append(packed)
        screen = tuple(mx.concatenate(parts) for parts in zip(*chunks))
        mx.eval(screen)
        return screen

    def project(self, h):
        head = self.lm.lm_head
        if self.screen is not None:
            n = self.limit
            w, scales, biases = self.screen
            coarse = mx.quantized_matmul(h[..., ::2], w, scales=scales,
                                         biases=biases, group_size=64, bits=2)
            # One MTP query at a time. Sort by ID to preserve tie order.
            z = coarse[0, -1].astype(mx.float32)
            if "bias" in head:
                z = z + 0.5 * head.bias
            ids = mx.argpartition(-z[self.prefix:], n - 1)[:n]
            ids = mx.sort(ids.astype(mx.int32)) + self.prefix
        else:
            extra = sorted({t for t in self.recent if t >= self.prefix})
            ids = mx.array(extra, dtype=mx.int32) if extra else None
        if self.lm.args.unemb_logits_in_fp32:
            h = h.astype(mx.float32)

        def rows(idx):
            if isinstance(head, nn.QuantizedLinear):
                biases = head.get("biases")
                y = mx.quantized_matmul(
                    h, head.weight[idx], scales=head.scales[idx],
                    biases=None if biases is None else biases[idx],
                    transpose=True, group_size=head.group_size,
                    bits=head.bits, mode=head.mode)
            else:
                y = h @ head.weight[idx].T
            return y + head.bias[idx] if "bias" in head else y

        if not self.prefix:
            return rows(ids), ids
        scores = rows(slice(self.prefix))
        if ids is None:
            return scores, None
        return (mx.concatenate([scores, rows(ids)], axis=-1),
                mx.concatenate([mx.arange(self.prefix), ids]))


class Mistral5Draft:
    """The pipeline's drafter protocol over the head: its cache holds the
    committed (hidden, next token) pairs, a draft chains on it and trims the
    chain back off. Confidence: a draft's probability under the head."""

    def __init__(self, model, model_dir):
        self.lm = model.language_model
        self._embed = self.lm.model.embed_tokens
        self.head = load_head(model_dir, model)
        lazy = os.getenv("STREAMLX_M5_LAZY_MIN", "auto")
        self.adaptive_chain = lazy == "auto"
        self.lazy_min = 0.0 if self.adaptive_chain else float(lazy)
        self.admit = os.getenv("STREAMLX_M5_ADMIT", "1") == "1"
        vocab = os.getenv("STREAMLX_M5_VOCAB", "auto")
        ranked = vocab == "auto"
        limit = 2048 if ranked else int(vocab)
        if not 0 <= self.lazy_min <= 1 or limit < 0:
            raise ValueError("Mistral 5 needs lazy_min in [0,1] and vocab >= 0")
        # Two channels per sample and 64 samples per quantization group.
        # Tiny heads, tied embeddings and incompatible widths stay full.
        self.vocab = None
        if (0 < limit < self.lm.args.vocab_size and "lm_head" in self.lm
                and (not ranked or self.lm.args.hidden_size % 128 == 0)):
            self.vocab = DraftVocabulary(self.lm, limit, ranked=ranked)
        self.reset()

    def reset(self) -> None:
        self.cache = self.head.make_cache()
        self.proposed = 0
        if self.vocab is not None:
            self.vocab.recent.clear()

    def prime_pairs(self, hidden, next_ids=None) -> None:
        if not hidden.shape[1]:
            return
        self.head(self._embed(next_ids), hidden, self.cache, cache_only=True)
        mx.eval([c.state for c in self.cache])
        if self.vocab is not None and self.vocab.screen is None:
            recent = self.vocab.recent
            recent.extend(next_ids[0, -recent.maxlen:].tolist())

    def draft(self, pairs, depth: int, *, extend=None):
        if not pairs or depth <= 0:
            return [], []
        if self.vocab is not None and self.vocab.screen is None:
            self.vocab.recent.extend(t for _, t in pairs)
        rows = mx.concatenate([h for h, _ in pairs], axis=1)
        toks = mx.array([[t for _, t in pairs]], dtype=mx.int32)
        if len(pairs) > 1:              # committed context, no output read
            self.head(self._embed(toks[:, :-1]), rows[:, :-1], self.cache,
                      cache_only=True)
        depth = min(depth, self.head.depth)
        out = self.head(self._embed(toks[:, -1:]), rows[:, -1:], self.cache)
        drafts, probs = [], []
        for j in range(depth):
            scores, ids = ((self.lm.project(out), None) if self.vocab is None
                           else self.vocab.project(out))
            logits = scores[:, -1]
            probs.append(mx.max(mx.softmax(logits.astype(mx.float32),
                                           axis=-1), axis=-1))
            idx = mx.argmax(logits, axis=-1)
            drafts.append(idx if ids is None else ids[idx])
            if j + 1 < depth:
                if j == 0 and (self.lazy_min or extend is not None):
                    mx.eval(drafts, probs)
                    c = probs[0].item()
                    if c < self.lazy_min or (extend is not None and not extend(c)):
                        break
                out = self.head(self._embed(drafts[-1].reshape(1, 1)), out,
                                self.cache)
        mx.eval(drafts, probs)
        self.proposed += len(drafts)
        for c in self.cache:
            c.trim(len(drafts) - 1)
        return ([int(d.item()) for d in drafts],
                [float(p.item()) for p in probs])


# -- checkpoint loading ------------------------------------------------------
def _load_weights(module, root, cfg, *, mtp=False):
    """Match the checkpoint's per-layer quantization before strict loading.

    The trunk keeps its language_model prefix. The standalone draft head
    uses paths relative to language_model.mtp, including for quantization.
    """
    prefix = MTP_PREFIX if mtp else ""
    weights = {k.removeprefix(prefix): v
               for shard in sorted(root.glob("model*.safetensors"))
               for k, v in mx.load(str(shard)).items()
               if k.startswith("language_model.") and k.startswith(MTP_PREFIX) == mtp}
    if mtp and not weights:
        raise ValueError(f"{root}: no {MTP_PREFIX}* tensors")
    quant = cfg.get("quantization") or {}
    default = {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}

    def quantized(path, _module):
        return f"{path}.scales" in weights and dict(quant.get(prefix + path, default))

    nn.quantize(module, class_predicate=quantized)
    module.load_weights(list(weights.items()), strict=True)


def load_head(model_dir, model) -> MTPHead:
    root = Path(model_dir)
    cfg = read_config(root)
    mtp = cfg["text_config"].get("mtp_config") or {}
    if not mtp:
        raise ValueError(f"{root}: no mtp_config in the text config")
    taps = mtp.get("target_activation_layers", "-1")
    if str(taps).strip("[] ") not in ("-1", "None") or mtp.get("dspark"):
        raise NotImplementedError(
            f"Mistral 5 draft head: target_activation_layers {taps!r}, dspark "
            f"{mtp.get('dspark')!r} (this head reads the model's output and "
            "chains its own)")
    head = MTPHead(model.language_model.args, mtp)
    _load_weights(head, root, cfg, mtp=True)
    mx.eval(head.parameters())
    head.eval()
    return head


def build(model_dir, model_config=None) -> Mistral5Text:
    """Load the trunk lazily so the streaming wrapper can replace its experts."""
    cfg = read_config(model_dir)
    args = ModelArgs.from_dict({**cfg["text_config"], **(model_config or {})})
    text = Mistral5Text(args)
    _load_weights(text, Path(model_dir), cfg)
    return text


def load_mistral5(model_dir, tokenizer_config=None, model_config=None):
    """load_streaming_model's loader: build()'s model and the tokenizer."""
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    text = build(model_dir, model_config)
    cfg = read_config(model_dir)
    eos = cfg.get("eos_token_id", cfg["text_config"].get("eos_token_id"))
    tok = load_tokenizer(Path(model_dir),
                         tokenizer_config_extra=tokenizer_config or {},
                         eos_token_ids=[eos] if isinstance(eos, int) else eos)
    return text, tok
