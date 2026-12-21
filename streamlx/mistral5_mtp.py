"""Mistral 5's draft head (the `mtp_config` of mistral_large5 checkpoints,
their `language_model.mtp.` tensors) for the pipeline, held in memory with
its routed experts: it drafts between the pipeline's steps, where a read
would hold up every stream (NemoChonk-Nano's: 1.69 GiB, 1.59 of it its own
512 experts).

One block (n_layers of them, each on the one before's output) applied in a
chain up to `depth` times:
  x   = eagle_linear([norm_e(embed(token)), norm_h(hidden)])
  r   = x + attention(input_layernorm(x))       NoPE multi-query, indexer
  out = norm(r + moe(post_attention_layernorm(r), shortcut_norm(x)))
`hidden` is the model's output before its logits (the streams' readout) at
the position whose next token is `token`; `out` there predicts the token
after it through the model's own lm_head, and `out` with that token is the
chain's next input. The head's cache holds committed positions only: a
draft chains on it and trims the chain back off. The context it needs no
output for (the prompt, positions committed before the last) only puts
keys into its cache: the attention, the experts and the logits there are
never computed.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache

from . import mistral5 as m5
from .stindex import read_config

PREFIX = "language_model.mtp."


class MTPBlock(nn.Module):
    """The head's block: one residual (not the model's streams); the MoE
    routes a norm of the block's input (shortcut_moe), else its FFN input."""

    def __init__(self, a: m5.ModelArgs, cfg: dict):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.self_attn = m5.Attention(a)
        self.post_attention_layernorm = nn.RMSNorm(a.hidden_size,
                                                   eps=a.rms_norm_eps)
        self.shortcut_moe = bool(cfg.get("shortcut_moe"))
        self.mlp = (m5.LatentMoE(a, streams=False) if cfg.get("is_moe", True)
                    else m5.FFN(a.hidden_size, a.intermediate_size,
                                a.activation_tanh_clamp_scale))

    def __call__(self, x, residual, mask=None, cache=None):
        """(the FFN's output, the residual before it): the next block adds
        them, the head's norm takes their sum."""
        r = x if residual is None else residual + x
        r2 = r + self.self_attn(self.input_layernorm(r), mask=mask,
                                cache=cache)
        xn = self.post_attention_layernorm(r2)
        if not isinstance(self.mlp, m5.LatentMoE):
            return self.mlp(xn), r2
        return self.mlp(xn, self.mlp.shortcut_norm(r) if self.shortcut_moe
                        else xn), r2

    def remember(self, x, residual, cache) -> None:
        r = x if residual is None else residual + x
        self.self_attn.remember(self.input_layernorm(r), cache)


class MTPHead(nn.Module):
    """The head's parameters at the checkpoint's paths under
    `language_model.mtp.`; the embedding and lm_head are the model's."""

    def __init__(self, a: m5.ModelArgs, cfg: dict):
        super().__init__()
        self.depth = int(cfg.get("depth") or 1)
        if cfg.get("norm_strategy", "megatron") == "megatron":
            self.norm_e = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
            self.norm_h = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.eagle_linear = nn.Linear(2 * a.hidden_size, a.hidden_size,
                                      bias=False)
        dsa = cfg.get("dsa") or {}
        b = replace(a, index_topk=dsa.get("topk"),
                    index_n_heads=dsa.get("n_heads", a.index_n_heads),
                    index_head_dim=dsa.get("head_dim", a.index_head_dim),
                    indexer_norm_eps=dsa.get("norm_eps", a.indexer_norm_eps))
        self.layers = [MTPBlock(b, cfg)
                       for _ in range(int(cfg.get("n_layers") or 1))]
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)

    def make_cache(self) -> list:
        return [KVCache() if layer.self_attn.indexer is None
                else CacheList(KVCache(), KVCache()) for layer in self.layers]

    def _input(self, e, h):
        if "norm_e" in self:
            e, h = self.norm_e(e), self.norm_h(h)
        return self.eagle_linear(mx.concatenate([e, h], axis=-1))

    def __call__(self, e, h, cache):
        """The head's output (normed) at the positions of the token
        embeddings e and the model's hiddens h, [B, T, D] each."""
        x = self._input(e, h)
        first = cache[0][0] if isinstance(cache[0], CacheList) else cache[0]
        mask = create_attention_mask(x, first)
        residual = None
        for layer, c in zip(self.layers, cache):
            x, residual = layer(x, residual, mask=mask, cache=c)
        return self.norm(residual + x)

    def remember(self, e, h, cache) -> None:
        """Positions whose outputs nothing reads: only their keys into the
        cache (a later block's would need the one before's output)."""
        if len(self.layers) > 1:
            self(e, h, cache)
            return
        self.layers[0].remember(self._input(e, h), None, cache[0])


def load_head(model_dir, model) -> MTPHead:
    """The checkpoint's head for `model` (mistral5.build's), quantized as the
    checkpoint's table says and read into memory."""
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
    weights = {}
    for shard in sorted(root.glob("model*.safetensors")):
        weights.update((k[len(PREFIX):], v)
                       for k, v in mx.load(str(shard)).items()
                       if k.startswith(PREFIX))
    if not weights:
        raise ValueError(f"{root}: no {PREFIX}* tensors")
    head = MTPHead(model.language_model.args, mtp)
    quant = cfg.get("quantization") or {}
    default = {k: quant[k] for k in ("group_size", "bits", "mode")
               if k in quant}

    def quantized(path, _module):
        return (f"{path}.scales" in weights
                and dict(quant.get(PREFIX + path, default)))

    nn.quantize(head, class_predicate=quantized)
    head.load_weights(list(weights.items()), strict=True)
    del weights
    mx.eval(head.parameters())
    head.eval()
    return head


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
        self.head = load_head(model_dir, model)
        self.cache = None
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
        self.proposed = 0

    def reset(self) -> None:
        self.cache = self.head.make_cache()
        self.proposed = 0
        if self.vocab is not None:
            self.vocab.recent.clear()

    def _embed(self, ids):
        return self.lm.model.embed_tokens(ids)

    def prime_pairs(self, hidden, next_ids=None) -> None:
        if not hidden.shape[1]:
            return
        if self.cache is None:
            self.reset()
        self.head.remember(self._embed(next_ids), hidden, self.cache)
        mx.eval([c.state for c in self.cache])
        if self.vocab is not None and self.vocab.screen is None:
            recent = self.vocab.recent
            recent.extend(next_ids[0, -recent.maxlen:].tolist())

    def draft(self, pairs, depth: int, *, extend=None):
        if not pairs or depth <= 0:
            return [], []
        if self.cache is None:
            self.reset()
        if self.vocab is not None and self.vocab.screen is None:
            self.vocab.recent.extend(t for _, t in pairs)
        rows = mx.concatenate([h for h, _ in pairs], axis=1)
        toks = mx.array([[t for _, t in pairs]], dtype=mx.int32)
        if len(pairs) > 1:              # committed context, no output read
            self.head.remember(self._embed(toks[:, :-1]), rows[:, :-1],
                               self.cache)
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
