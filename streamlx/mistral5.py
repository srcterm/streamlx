"""Mistral 5 (`mistral_large5`: NemoChonk-Nano-95B-A7B-Preview), the language
model, for the MLX exports on the Hub (oMLX's oQ quants among them), which
neither mlx-lm nor mlx-vlm runs yet. streamlx's own port, after two others:
mlx-lm's open pull request #2203 (the layout of the code, a token's updates
run as steps of mlx-lm's gated-delta kernel) and oMLX's (jundot/omlx#6567:
the tensor names these exports carry, float32 where values mix). The modules
are named as the checkpoint stores them, so it loads as it is. The vision
encoder stays on disk; the MTP head is the pipeline's draft head
(mistral5_mtp), whose streams split the blocks here (Mistral5Adapter).

A block's residual is num_residual_streams copies: a read mixes them
(weights sigmoid(read_logit)) before a norm, a write keeps each by
1 - max_forget * sigmoid(-retention_logit) and adds the update times
2 * sigmoid(write_logit).
    read -> mixer -> write [-> read -> FFN -> write]
The mixer is Gated DeltaProduct linear attention ("M") or NoPE multi-query
attention ("*") whose indexer picks index_topk keys a query once the context
is longer. The FFN is dense ("-") or a latent MoE ("E"): the routed experts
work in a moe_latent_size space, routed by a read of the block's input (the
shortcut), each expert w1, a tanh-clamped squared ReLU, w2 (no gate), which
streamlx streams like any switch_mlp.

Gated DeltaProduct: a token decays the state by g, makes num_householder
delta-rule updates (L2-normalized keys), then its normalized query reads the
state. mlx-lm's gated-delta kernel runs that with each update as a step: the
decay rides a token's first step, its read is its last step's.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import (
    compute_g,
    gated_delta_kernel,
    gated_delta_ops,
    normalize_qk,
)
from mlx_lm.models.switch_layers import (
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from .pipeline_adapters import StandardMoEAdapter, VlmTextModel
from .stindex import read_config

F32 = mx.float32
# A one-token call with streamed experts runs the block's mixer and shared
# expert while the switch reads the routed experts (LatentMoE.__call__);
# STREAMLX_M5_DURING_READS=0 runs them after, as before (for A/Bs).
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
    mtp_config: dict | None = None        # the draft head's (mistral5_mtp)

    def __post_init__(self):
        # a block: its mixer (M or *), then at most one FFN (- or E)
        pattern = self.hybrid_layer_pattern
        self.blocks = re.findall(r"[M*][-E]?", pattern)
        if not self.blocks or "".join(self.blocks) != pattern:
            raise ValueError(f"Mistral 5: hybrid_layer_pattern {pattern!r}")
        self.num_hidden_layers = len(self.blocks)
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim
        # what this port does not run: shared or dense index_topk modes
        # (every attention block here picks its own keys), fewer key heads
        # than value heads in the linear attention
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


class ClampedReLU2(nn.Module):
    """relu(limit * tanh(x / limit)) ** 2, the clamp in float32."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = float(limit)

    def __call__(self, x):
        return _clamped_relu2(x, self.limit)


class FFN(nn.Module):
    """w1, the activation, w2: a dense block's FFN, the shared expert."""

    def __init__(self, dims: int, hidden: int, limit: float):
        super().__init__()
        self.w1 = nn.Linear(dims, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dims, bias=False)
        self.activation = ClampedReLU2(limit)

    def __call__(self, x):
        return self.w2(self.activation(self.w1(x)))


class SwitchFFN(nn.Module):
    """The routed experts, FFN an expert (mlx-lm's SwitchGLU with no gate).
    streamlx streams w1 and w2 and runs `activation` between them."""

    def __init__(self, dims: int, hidden: int, n: int, limit: float):
        super().__init__()
        self.w1 = SwitchLinear(dims, hidden, n, bias=False)
        self.w2 = SwitchLinear(hidden, dims, n, bias=False)
        self.activation = ClampedReLU2(limit)

    def __call__(self, x, indices):
        x = mx.expand_dims(x, (-2, -3))
        srt = indices.size >= 64              # where SwitchGLU sorts
        idx, inv = indices, None
        if srt:
            x, idx, inv = _gather_sort(x, indices)
        y = self.w1(x, idx, sorted_indices=srt)
        y = self.w2(self.activation(y), idx, sorted_indices=srt)
        if srt:
            y = _scatter_unsort(y, inv, indices.shape)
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
        self.shortcut_norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.gate = nn.Linear(a.hidden_size, a.n_routed_experts, bias=False)
        if a.use_load_balancing_bias:
            self.router_biases = mx.zeros((a.n_routed_experts,), dtype=F32)
        self.routed_expert_down_proj = nn.Linear(a.hidden_size,
                                                 a.moe_latent_size, bias=False)
        self.routed_expert_norm = nn.RMSNorm(a.moe_latent_size,
                                             eps=a.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(a.moe_latent_size,
                                               a.hidden_size, bias=False)
        self.switch_mlp = SwitchFFN(a.moe_latent_size, a.moe_intermediate_size,
                                    a.n_routed_experts,
                                    a.activation_tanh_clamp_scale)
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
            # One token, experts streamed: the router reads the block's
            # input, so its sync does not wait for the mixer. The mixer (in
            # x's graph) and the shared expert then run while the switch
            # reads the routed experts, not after (pool.during_reads).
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
    q, k = normalize_qk(q.astype(F32), k.astype(F32), inv_scale=dk**-0.5,
                        eps=1e-6)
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
    run = (gated_delta_kernel if mx.default_device() == mx.gpu
           else gated_delta_ops)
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
        g = compute_g(self.A_log, db[..., :h], self.dt_bias)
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

    def keys(self, x):
        """x's keys [B, 1, T, dim]."""
        b, t, _ = x.shape
        return self.k_norm(self.wk(x)).reshape(b, 1, t, self.dim)

    def __call__(self, x, cache=None):
        """Key positions [B, 1, T, topk]; None while every query may see
        all the keys it can (at most topk of them)."""
        b, t, _ = x.shape
        k = self.keys(x)
        if cache is not None:             # its keys only: no values
            k, _ = cache.update_and_fetch(k, k[..., :0])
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

    def remember(self, x, cache) -> None:
        """x's keys and values, and its indexer's keys, into the cache, the
        attention itself not computed: context whose outputs nothing reads
        (the draft head's, mistral5_mtp)."""
        _q, k, v = self.project(x)
        if self.indexer is None:
            cache.update_and_fetch(k, v)
            return
        cache[0].update_and_fetch(k, v)
        ik = self.indexer.keys(x)
        cache[1].update_and_fetch(ik, ik[..., :0])

    def __call__(self, x, mask=None, cache=None):
        b, t, _ = x.shape
        q, k, v = self.project(x)
        if self.indexer is None:
            kv, ix = cache, None
        else:
            kv, ix = (None, None) if cache is None else (cache[0], cache[1])
        if kv is not None:
            k, v = kv.update_and_fetch(k, v)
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
        self.input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.attention_wide_residual = StreamLink(n, forget)
        self.self_attn = GDPAttention(a) if self.is_linear else Attention(a)
        if spec[1:]:
            self.post_attention_layernorm = nn.RMSNorm(a.hidden_size,
                                                       eps=a.rms_norm_eps)
            self.ffn_wide_residual = StreamLink(n, forget)
            self.mlp = (LatentMoE(a) if spec[1] == "E" else
                        FFN(a.hidden_size, a.intermediate_size,
                            a.activation_tanh_clamp_scale))

    def __call__(self, streams, mask=None, cache=None):
        streams, x, short = self.mix(streams, mask, cache)
        if "mlp" not in self:
            return streams
        return self.ffn(streams, x, short)

    def mix(self, streams, mask=None, cache=None):
        """The block up to its FFN: (the streams after the mixer's write,
        the FFN's input, the MoE's shortcut). The pipeline's split routes
        the shortcut, then computes ffn() with a stream's own experts."""
        mlp = self.mlp if "mlp" in self else None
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
        if short is None:
            y = self.mlp(x)
        elif routed is None:
            y = self.mlp(x, short)
        else:
            y = self.mlp.experts(x, short, *routed, shared)
        return self.ffn_wide_residual.write(streams, y)


class TextModel(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.streams = a.num_residual_streams
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [Block(a, spec) for spec in a.blocks]
        self.wide_residual_readout = StreamRead(a.num_residual_streams)
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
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
        if isinstance(fa, CacheList):
            fa = fa[0]
        return (create_attention_mask(h, fa),
                None if self.ssm_idx is None
                else create_ssm_mask(h, cache[self.ssm_idx]))

    def widen(self, h):
        """The residual streams of embeddings h: num_residual_streams
        copies."""
        return mx.broadcast_to(h[:, :, None],
                               (*h.shape[:2], self.streams, h.shape[-1]))

    def readout(self, streams):
        """The streams' final mix, normed: the model's output (and the hidden
        the draft head takes, mistral5_mtp)."""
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
        return [ArraysCache(size=2) if layer.is_linear
                else KVCache() if layer.self_attn.indexer is None
                else CacheList(KVCache(), KVCache())
                for layer in self.model.layers]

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
    """The pipeline's split of the blocks (PipelinedDecoder): a stream
    carries its token's residual streams; begin() runs the block's mix() and
    routes the MoE's shortcut (LatentMoE.route), finish() its ffn() with the
    stream's own experts. Both are the block's own methods, so a stream
    computes its token as the model's forward does, bit for bit. Every cache
    write is in begin(). The draft head (mistral5_mtp) takes the streams'
    readout, the model's output before the logits."""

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

    def draft(self, pairs, depth, *, extend=None):
        if extend is None:
            return super().draft(pairs, depth)
        return self.drafter.draft(pairs, depth, extend=extend)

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
        # the routing reads the block's input: the mixer (x's graph) and the
        # shared expert run while the stream's experts are read
        # (state.during_reads, dispatched by the pipeline once routed)
        shared = (layer.mlp.shared_experts(x)
                  if routed is not None and DURING_READS else None)
        return SimpleNamespace(
            h=streams, x=x, short=short, layer=layer, routed=routed,
            shared=shared, during_reads=None if shared is None else (shared,),
            inds=mx.zeros((0,), mx.uint32) if routed is None else routed[0])

    def finish(self, l, st):
        if "mlp" not in st.layer:
            return st.h
        return st.layer.ffn(st.h, st.x, st.short, st.routed, st.shared)

    def forward_taps(self, ids, cache):
        """The model's forward, and with a draft head its output before the
        logits at every position (the head's context)."""
        out = self.model.forward(ids, cache)
        return out.logits, (None if self.drafter is None else out.hidden_states)


def build(model_dir, model_config=None) -> Mistral5Text:
    """The language model with lazy weights (not the vision encoder's, nor
    the MTP head's: mistral5_mtp loads that), quantized as the checkpoint's
    table says."""
    root = Path(model_dir)
    cfg = read_config(root)
    text = Mistral5Text(ModelArgs.from_dict({**cfg["text_config"],
                                             **(model_config or {})}))
    weights = {}
    for shard in sorted(root.glob("model*.safetensors")):
        weights.update((k, v) for k, v in mx.load(str(shard)).items()
                       if k.startswith("language_model.")
                       and not k.startswith("language_model.mtp."))
    quant = cfg.get("quantization") or {}
    default = {k: quant[k] for k in ("group_size", "bits", "mode")
               if k in quant}

    def quantized(path, _module):
        return f"{path}.scales" in weights and dict(quant.get(path, default))

    nn.quantize(text, class_predicate=quantized)
    text.load_weights(list(weights.items()), strict=True)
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
