"""Generic pipeline adapter for mlx-lm-shaped MoE decoders.

Covers the common mlx-lm layer shape

    r = attn(norm1(x), mask=mask, cache=cache);  h = x + r
    r = mlp(norm2(h));                out = h + r

with a MoE block that calls ``switch_mlp(x, inds)`` somewhere inside
(qwen3_moe, mixtral-likes, laguna, glm4_moe, ...). Nothing about the
block's ROUTING is re-typed here (a host's fused router kernel can differ
from the reference chain by ULPs, enough to walk a greedy sequence off
the host's own output): the
routing indices are captured by running the block itself with the
switch temporarily replaced by a recording stub (the gate matmul and any
shared expert run twice per layer, a few percent of the layer; the
expert gather runs once), and ``finish`` calls the block for real, so
whatever routing op is installed on the block class is the one used.

Drafting: an mlx-vlm drafter (DSpark / DFlash / MTP heads, ``pip install
mlx-vlm``; ``load_drafter``). Without one the core runs K=1.

Other layer shapes have their own adapters (``adapter_for``):
mistral_large4 here, deepseek_v41, qwen4_exp, inkling2 and mistral_large5
(mistral5) in their modules.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

from .reader import close_rows
from .stindex import read_config, read_weight_map

_ATTN = ("self_attn", "attention", "attn")
_NORM1 = ("input_layernorm", "attention_norm", "ln_1", "pre_attention_layernorm")
_NORM2 = ("post_attention_layernorm", "ffn_norm", "ln_2", "pre_mlp_layernorm")
_MLP = ("mlp", "ffn", "feed_forward", "block_sparse_moe")


class LayerView:
    """Layer `layer`'s entry of a shared or composite prompt cache."""
    __slots__ = ("entry", "layer")

    def __init__(self, entry, layer: int):
        self.entry, self.layer = entry, layer


@contextmanager
def patched_attrs(*patches):
    """Temporarily replace `(obj, name, value)` attributes and restore them."""
    applied = []
    try:
        for obj, name, val in patches:
            orig = getattr(obj, name)
            setattr(obj, name, val)
            applied.append((obj, name, orig))
        yield
    finally:
        for obj, name, orig in reversed(applied):
            setattr(obj, name, orig)


class VlmTextModel(nn.Module):
    """Wrap an mlx-vlm language_model as an mlx-lm-shaped text model."""

    def __init__(self, lm, model_type: str, cfg, fields: tuple[str, ...]):
        super().__init__()
        self.language_model = lm
        self.model_type = model_type
        self.args = SimpleNamespace(
            model_type=model_type,
            **{k: getattr(cfg, k) for k in fields})

    @property
    def layers(self):
        return self.language_model.layers

    def row_tables(self) -> list:
        """The memory-mapped lookup tables (mlx-vlm row stores) whose rows
        the model reads from the SSD: install_rows reads them by RowReader."""
        return []

    def close(self) -> None:
        """Close the lookup tables' row readers (idempotent)."""
        close_rows(self.row_tables())

    def make_cache(self):
        return self.language_model.make_cache()

    def forward(self, inputs, cache=None, **kw):
        return self.language_model(inputs, cache=cache, **kw)

    def __call__(self, inputs, cache=None, **kw):
        return self.forward(inputs, cache=cache, **kw).logits


def token_ids(tok) -> mx.array:
    """[1, 1] ids of one token for a plain step: an id, or the step before's
    argmax still being computed (a step queued ahead; the pipeline's
    _plain_queue)."""
    if isinstance(tok, mx.array):
        return tok.reshape(1, 1).astype(mx.int32)
    return mx.array([[tok]])


def greedy(logits: mx.array) -> mx.array:
    """The ids mlx-lm's greedy sampler takes from `logits` (a token a row, on
    the last axis): the argmax of the log-probabilities generate_step
    computes, in the logits' dtype, not of the logits. Two bf16 logits a
    step apart can normalize to the same value, and then the first id wins."""
    return mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True),
                     axis=-1)


def _taken(c):
    """The tokens one layer's cache has taken in; None where it does not
    count them (a recurrent state). A CacheList counts by its members
    (DeepSeek-V3.2's attention and indexer). A batch cache counts them in
    _idx (its offset is the rows' padding); a rotating window's _idx is
    where it writes next, which wraps, and its count is its offset."""
    if type(c).__name__ == "CacheList":
        return next((n for n in map(_taken, c.caches) if n is not None), None)
    for obj in (c, getattr(c, "kv_cache", None)):
        if obj is None or not hasattr(obj, "_idx"):
            continue
        if not hasattr(obj, "max_size"):
            return int(obj._idx)
        return int(getattr(obj, "_offset", obj.offset))
    off = getattr(c, "offset", None)
    if off is None:
        return None
    return int(off.reshape(-1)[0].item()) if isinstance(off, mx.array) else int(off)


def _pick(obj, names, what):
    for n in names:
        if getattr(obj, n, None) is not None:
            return n
    raise AttributeError(f"generic pipeline adapter: no {what} among {names} "
                         f"on {type(obj).__name__}")


class _SwitchStub:
    """Stands in for switch_mlp during routing capture: records the
    indices, returns zeros of the gather's shape, touches no pool."""

    def __init__(self, dim: int):
        self.dim = dim
        self.inds = None

    def __call__(self, x, inds, *a, **kw):
        self.inds = inds
        return mx.zeros(tuple(x.shape[:-1]) + (int(inds.shape[-1]), self.dim),
                        dtype=x.dtype)


class StandardMoEAdapter:
    # begin() routes with the block's own code (the switch stub), so the
    # pipeline may hand that routing to the block's switch call in finish()
    exact_routing = True
    # plain() takes a token id still being computed without waiting for it
    # (the decoder may then queue a plain step on the one before's argmax);
    # False where the forward reads the id on the host (embedding rows
    # looked up from the SSD)
    plain_lazy = True

    def __init__(self, model, drafter=None):
        self.model = model
        inner = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model
        self.inner = inner
        self.layers = list(inner.layers)
        self.embed_tokens = inner.embed_tokens
        self.final_norm = getattr(inner, "norm", None)
        self.lm_head = getattr(model, "lm_head", None)
        first = next(l for l in self.layers if _find_switch(l) is not None)
        self._attn = _pick(first, _ATTN, "attention")
        self._norm1 = _pick(first, _NORM1, "pre-attention norm")
        self._norm2 = _pick(first, _NORM2, "pre-mlp norm")
        self._mlp = _pick(first, _MLP, "mlp/moe block")
        self._switch_attr = {}
        for l in self.layers:
            blk = getattr(l, self._mlp, None)
            self._switch_attr[id(blk)] = _find_switch(l)
        self.drafter = drafter
        # a block drafter (DSpark, DFlash) reads these layers' outputs,
        # concatenated in its order; other drafters read the last layer's
        self.tap_layers = tuple(getattr(drafter, "tap_layers", None) or ())
        self.taps = frozenset(self.tap_layers)

    def views(self, cache):
        """The core's per-layer cache list for the model's prompt cache."""
        return cache

    # -- token entry / exit ----------------------------------------------------
    def prep(self, tok: int, offset: int):
        ids = mx.array([[tok]])
        pos = SimpleNamespace(taps={}) if self.taps else None
        return ids, self.embed_tokens(ids), pos

    def offset(self, cache) -> int:
        """Tokens the cache has taken in: the first layer's that counts them
        (_taken)."""
        return next((n for n in map(_taken, cache) if n is not None), 0)

    def masks(self, h, cache):
        try:
            from mlx_lm.models.base import create_attention_mask
        except ImportError:    # mlx-lm's layout from 11-19 (#2082)
            from mlx_lm.layers.attention import create_attention_mask

        return create_attention_mask(h, cache[0] if cache else None)

    def logits(self, h):
        out = self.final_norm(h) if self.final_norm is not None else h
        if self.lm_head is not None:
            return self.lm_head(out)
        return self.embed_tokens.as_linear(out)

    # -- the layer split -------------------------------------------------------
    def begin(self, l, h, ids, ctx, cache, pos):
        layer = self.layers[l]
        attn = getattr(layer, self._attn)
        # mask and cache as keywords: mlx-lm's new cache API (#2135) makes them
        # keyword-only, and every mlx-lm release so far uses the same names
        r = attn(getattr(layer, self._norm1)(h), mask=ctx, cache=cache[l])
        h2 = h + r
        blk = getattr(layer, self._mlp, None)
        xn = getattr(layer, self._norm2)(h2)
        return SimpleNamespace(h=h2, xn=xn, inds=self._route(blk, xn), blk=blk,
                               pos=pos)

    def _route(self, blk, xn):
        """The block's routed expert ids for xn, captured by running it with
        the switch replaced by a recording stub (empty for a dense block)."""
        sw_name = self._switch_attr.get(id(blk))
        if sw_name is None:
            return mx.zeros((0,), dtype=mx.uint32)
        real = getattr(blk, sw_name)
        stub = _SwitchStub(int(xn.shape[-1]))
        setattr(blk, sw_name, stub)
        try:
            blk(xn)
        finally:
            setattr(blk, sw_name, real)
        return stub.inds

    def finish(self, l, st):
        h = st.h + st.blk(st.xn)
        if l in self.taps:
            st.pos.taps[l] = h
        return h

    def draft_hidden(self, h, pos):
        """A stream's hidden for its drafter: the tap layers' outputs
        concatenated, else the last layer's output."""
        if not self.taps:
            return h
        return mx.concatenate([pos.taps[i] for i in self.tap_layers], axis=-1)

    def plain(self, tok, cache):
        """The model's own one-token forward: the pipeline's plain_fn (tok an
        id or a queued step's argmax, token_ids). Returns (logits, the hidden
        draft_hidden gives; None without a head)."""
        return self.forward_taps(token_ids(tok), cache)

    def forward_taps(self, ids, cache):
        """The model's forward plus the draft head's context for every
        position (a prefill's): the tap layers' outputs, concatenated, else
        a head's last layer's; None without a head."""
        want = self.tap_layers or (
            (len(self.layers) - 1,) if self.drafter is not None else ())
        if not want:
            return self.model(ids, cache=cache), None
        with capture_layer_outputs(self.model, want) as got:
            logits = self.model(ids, cache=cache)
        return logits, mx.concatenate(
            [mx.concatenate(got[i], axis=1) for i in want], axis=-1)

    # -- a step's tokens in one forward (PipelinedDecoder._mode) ------------
    @staticmethod
    def _stays_trimmable(cache, add: int) -> bool:
        """Whether every cache entry is a known trimmable cache that will
        still be trimmable after `add` tokens (unfamiliar cache types
        conservatively retain a snapshot)."""
        for c in cache:
            cls = type(c).__name__
            if cls == "CacheList":
                if not StandardMoEAdapter._stays_trimmable(c.caches, add):
                    return False
            elif cls in ("KVCache", "QuantizedKVCache", "BatchKVCache"):
                if not c.is_trimmable():
                    return False
            elif cls == "RotatingKVCache":
                if not c.is_trimmable() or c.offset + add >= c.max_size:
                    return False
            elif cls == "BatchRotatingKVCache":
                if not c.is_trimmable() or c._offset + add >= c.max_size:
                    return False
            else:
                return False
        return True

    def verify(self, toks, cache):
        """The step's tokens through the model in one forward: (logits
        [1, K, V], the head's rows, what rollback() needs)."""
        from .pipeline import snapshot_cache

        snap = (None if self._stays_trimmable(cache, len(toks))
                else [snapshot_cache(c) for c in cache])
        logits, rows = self.forward_taps(mx.array([toks]), cache)
        return logits, rows, SimpleNamespace(snap=snap, toks=toks)

    def rollback(self, cache, rec, keep: int) -> None:
        """Keep only the step's first `keep` tokens in the caches: trimmed
        where every cache can be, else the caches as they were before the
        step and those tokens once more (a recurrent state, a window that
        has wrapped)."""
        from mlx_lm.models.cache import (can_trim_prompt_cache,
                                         trim_prompt_cache)

        from .pipeline import restore_cache

        r = len(rec.toks) - keep
        if r <= 0:
            return
        if can_trim_prompt_cache(cache):
            trim_prompt_cache(cache, r)
        else:
            for c, s in zip(cache, rec.snap):
                restore_cache(c, s)
            if keep:
                self.model(mx.array([rec.toks[:keep]]), cache=cache)
                mx.eval([c.state for c in cache])
        rec.toks = rec.toks[:keep]

    # -- drafting ----------------------------------------------------------------
    def reset_drafter(self) -> None:
        if self.drafter is not None:
            self.drafter.reset()

    def prime_pairs(self, hidden, next_ids) -> None:
        if self.drafter is not None:
            self.drafter.prime_pairs(hidden, next_ids)

    def feed_pairs(self, pairs) -> None:
        """Committed pairs while the pipeline's gate has drafting OFF:
        keep the head's cache exact without proposing."""
        if self.drafter is None or not pairs:
            return
        self.drafter.prime_pairs(mx.concatenate([h for h, _ in pairs], axis=1),
                                 mx.array([[t for _, t in pairs]]))

    def draft(self, pairs, depth: int, **kwargs):
        if self.drafter is None:
            return [], []
        return self.drafter.draft(pairs, depth, **kwargs)


class MistralLarge4Adapter(StandardMoEAdapter):
    """mlx-lm's mistral_large4: attention takes (mask, rope, log_pos, cache,
    shared_kv, prev_topk) and returns (out, topk), and the model threads
    per-token RoPE, latents shared across layers and the DSA indexer's top-k
    through its layers, so each stream carries its own (in `pos`)."""

    def __init__(self, model, drafter=None):
        super().__init__(model, drafter)
        from mlx_lm.models.mistral_large4 import _log_positions

        self._log_positions = _log_positions
        self._dims, self._freqs = self.inner.rope.dims, self.inner.rope.freqs()
        self._cap = getattr(model.text_args, "final_logit_softcapping", None)

    def prep(self, tok: int, offset: int):
        ids = mx.array([[tok]])
        dims, freqs = self._dims, self._freqs

        def rope(x):
            return mx.fast.rope(x, dims, traditional=True, base=None,
                                scale=1.0, offset=offset, freqs=freqs)

        pos = SimpleNamespace(rope=rope, log_pos=self._log_positions(offset, 1),
                              shared={}, topk=None, taps={})
        return ids, self.embed_tokens(ids), pos

    def offset(self, cache) -> int:
        return int(cache[0][0].offset)

    def masks(self, h, cache):
        return None                                   # one query per stream

    def logits(self, h):
        out = self.lm_head(self.final_norm(h))
        return mx.tanh(out / self._cap) * self._cap if self._cap else out

    def begin(self, l, h, ids, ctx, cache, pos):
        layer = self.layers[l]
        r, pos.topk = layer.self_attn(layer.input_layernorm(h), ctx, pos.rope,
                                      pos.log_pos, cache[l], pos.shared,
                                      pos.topk)
        h2 = h + r
        xn = layer.post_attention_layernorm(h2)
        return SimpleNamespace(h=h2, xn=xn, inds=self._route(layer.mlp, xn),
                               blk=layer.mlp, pos=pos)


class WholeModelAdapter(StandardMoEAdapter):
    """A model whose layers no adapter here splits (Qwen3.5's hybrid stack),
    with no draft head: no step runs as streams, but there is the model's
    own forward, for plain steps and for copied drafts checked in one
    forward (verify) while every expert is in memory."""
    begin = None

    def __init__(self, model):
        self.model, self.layers = model, list(model.layers)
        self.drafter, self.tap_layers, self.taps = None, (), frozenset()


# The mlx-lm types whose layers StandardMoEAdapter's split computes as their
# own forward does (tests: LayerShapes, a tiny random model of each). With no
# draft head another type gets WholeModelAdapter: HunYuan's attention, say,
# also returns its keys and values for the next layer, which the split
# cannot take.
_SPLIT = frozenset({"qwen3_moe", "qwen2_moe", "olmoe", "glm4_moe",
                    "glm4_moe_lite", "deepseek_v2", "deepseek_v3",
                    "deepseek_v32", "laguna", "ernie4_5_moe"})


def adapter_for(model, drafter=None):
    """The pipeline adapter for `model`'s decoder shape (with no draft head,
    WholeModelAdapter where the standard adapter's split is not known to
    compute the layers as they are: _SPLIT)."""
    mt = getattr(getattr(model, "args", None), "model_type", None)
    lm = getattr(getattr(model, "model", None), "language_model", None)
    visits = getattr(lm, "layer_visits", None)
    if visits is not None and len(visits) != len(model.layers):
        # a looped stack (Inkling 2 Mini) runs some layers more than once a
        # token, with caches and inputs of each pass: its drafts are checked
        # in one forward of the model's own (PipelinedDecoder._mode)
        if mt != "inkling2_loop":
            raise NotImplementedError(
                f"draft heads do not support looped models ({mt}): "
                "serve it with --draft-head none")
        from .inkling2 import Inkling2LoopAdapter

        return Inkling2LoopAdapter(model, drafter)
    if mt == "mistral_large4":
        return MistralLarge4Adapter(model, drafter)
    if mt == "deepseek_v41":
        from .deepseek_v41 import V41Adapter

        return V41Adapter(model, drafter)
    if mt == "qwen4_exp":
        from .qwen4_exp import Qwen4ExpAdapter

        return Qwen4ExpAdapter(model, drafter)
    if mt == "inkling2":
        from .inkling2 import Inkling2Adapter

        return Inkling2Adapter(model, drafter)
    if mt == "mistral_large5" and drafter is not None:
        from .mistral5 import Mistral5Adapter

        return Mistral5Adapter(model, drafter)
    if drafter is None and mt not in _SPLIT:
        return WholeModelAdapter(model)
    try:
        return StandardMoEAdapter(model, drafter)
    except (AttributeError, StopIteration):
        if drafter is not None:
            raise
        return WholeModelAdapter(model)


def headless_adapter(model, pools):
    """The adapter of a model with no draft head, for a decoder whose drafts
    are copies alone (pipeline.Lookup); None where they are off, or where
    the loader streams none of its experts (`pools` empty: mlx-lm's Mixtral
    keeps them in block_sparse_moe): the model then decodes as mlx-lm's."""
    from .pipeline import LOOKUP

    if LOOKUP <= 0 or not pools:
        return None
    try:
        return adapter_for(model)
    except NotImplementedError:      # a looped stack that is not Inkling 2's
        return None


@contextmanager
def capture_layer_outputs(model, layer_ids):
    """Record model.layers[i]'s output for every i in layer_ids during the
    forwards inside the block: yields {i: [output per call]} (a prefill's
    draft-head context). A layer whose class and that class's parent are
    both wrapped (a fused layer falling back to mlx-lm's visit beside one
    that kept it) is recorded once a call, at its own class."""
    layers = model.layers
    want = {id(layers[i]): i for i in layer_ids}
    out = {i: [] for i in layer_ids}
    patched = {type(layers[i]) for i in layer_ids}
    orig = {cls: cls.__call__ for cls in patched}
    inside = set()                   # the layers whose call is under way

    def wrap(cls):
        def call(self, *a, **kw):
            if id(self) in inside:   # its own class's call reached this one
                return orig[cls](self, *a, **kw)
            inside.add(id(self))
            try:
                res = orig[cls](self, *a, **kw)
            finally:
                inside.discard(id(self))
            i = want.get(id(self))
            if i is not None:
                out[i].append(res[0] if isinstance(res, tuple) else res)
            return res
        return call

    for cls in patched:
        cls.__call__ = wrap(cls)
    try:
        yield out
    finally:
        for cls, f in orig.items():
            cls.__call__ = f


def _find_switch(layer):
    for name in _MLP:
        blk = getattr(layer, name, None)
        if blk is None:
            continue
        for sw in ("switch_mlp", "experts"):
            if getattr(blk, sw, None) is not None and callable(getattr(blk, sw)):
                return sw
    return None


class VlmDrafter:
    """The pipeline's drafter protocol over an mlx-vlm block drafter: it
    drafts a block after the last committed token from the target's
    tap-layer outputs, which the pairs carry (the adapter's draft_hidden).
    Its caches hold committed context only, so rejected drafts need no
    rollback. Context that arrives without a draft (the prompt, gated-off
    steps) waits and goes in with the next block; with every draft layer
    windowed only the last window of it is kept (the head's RoPE is
    relative, so the shift is exact)."""

    def __init__(self, draft, model):
        cfg = draft.config
        self.head = draft
        self.tap_layers = tuple(cfg.target_layer_ids)
        self.depth = int(getattr(cfg, "runtime_block_size", None)
                         or cfg.block_size) - 1
        windows = list(getattr(cfg, "windows", None) or [None])
        self._keep = None if None in windows else max(windows)
        draft.bind(_vlm_target(model, cfg))
        self.cache = None
        self.pending = []
        self._drop = 0

    def reset(self) -> None:
        self.cache = self.head.make_cache()
        self.pending = []
        self._drop = 0

    def _pending_parts(self) -> list:
        drop = getattr(self, "_drop", 0)
        if not self.pending or not drop:
            return list(self.pending)
        return [self.pending[0][:, drop:]] + self.pending[1:]

    def prime_pairs(self, hidden, next_ids=None) -> None:
        m = int(hidden.shape[1])
        if not m:
            return
        keep = self._keep
        if keep is None:
            self.pending.append(hidden)
            return
        if keep <= 0:
            self.pending = []
            self._drop = 0
            return
        if m >= keep:
            # Detach oversized prefill chunks into a compact `keep`-row buffer
            # so the full chunk Metal allocation can be freed immediately.
            if m > keep:
                hidden = mx.array(hidden[:, -keep:])
                mx.eval(hidden)
            self.pending = [hidden]
            self._drop = 0
            return
        # Track the trimmed prefix via an integer offset `_drop` on pending[0]
        # instead of chaining lazy slice or concat ops while gated off.
        self.pending.append(hidden)
        drop = getattr(self, "_drop", 0)
        excess = sum(int(h.shape[1]) for h in self.pending) - drop - keep
        while excess > 0 and self.pending:
            head_rem = int(self.pending[0].shape[1]) - drop
            if excess >= head_rem:
                self.pending.pop(0)
                excess -= head_rem
                drop = 0
            else:
                drop += excess
                excess = 0
        self._drop = drop

    def draft(self, pairs, depth: int):
        if self.cache is None or not pairs or depth <= 0:
            return [], []
        hidden = mx.concatenate(self._pending_parts() + [h for h, _ in pairs],
                                axis=1)
        self.pending = []
        self._drop = 0
        probs = []

        def greedy(logits):
            probs.append(mx.max(mx.softmax(logits.astype(mx.float32), axis=-1),
                                axis=-1))
            return mx.argmax(logits, axis=-1)

        toks = self.head.draft_block(pairs[-1][1], hidden, self.cache,
                                      min(depth, self.depth) + 1, greedy)
        mx.eval(toks, *probs)
        return toks.reshape(-1).tolist(), [float(p.item()) for p in probs]


class VlmMtpDrafter:
    """The pipeline's drafter protocol over an mlx-vlm autoregressive MTP head
    (Qwen3.8's): the head's cache holds committed (hidden, next token) pairs,
    a draft chains on it and trims the chain back off."""

    def __init__(self, head, model):
        self.head = head.bind(model)

    def reset(self) -> None:
        self.head._cache = self.head.make_cache()
        self.head._next_position = 0

    def prime_pairs(self, hidden, next_ids=None) -> None:
        if hidden.shape[1]:
            lg, h = self.head._forward_tokens(next_ids, hidden, mx.int32)
            mx.eval(lg, h)

    def draft(self, pairs, depth: int):
        if not pairs or depth <= 0:
            return [], []
        rows = mx.concatenate([h for h, _ in pairs], axis=1)
        toks = mx.array([[t for _, t in pairs]], dtype=mx.int32)
        out, h = self.head._forward_tokens(toks, rows, mx.int32)
        h, drafts, probs = h[:, -1:], [], []
        for j in range(depth):
            logits = self.head._lm_head_fn(out[:, -1:])
            probs.append(mx.max(mx.softmax(logits.astype(mx.float32), axis=-1),
                                axis=-1))
            drafts.append(mx.argmax(logits, axis=-1))
            if j + 1 < depth:
                out, h = self.head._forward_tokens(drafts[-1], h, mx.int32)
        mx.eval(drafts, probs)
        for c in self.head._cache:
            c.trim(depth - 1)
        self.head._next_position -= depth - 1
        return ([int(d.item()) for d in drafts],
                [float(p.item()) for p in probs])


def _vlm_target(model, cfg):
    """What an mlx-vlm drafter's bind() reads off its target (its own
    model class), for an mlx-lm model: language_model.{args, model,
    lm_head}, args carrying mlx-vlm's text model_type."""
    args = getattr(model, "text_args", None) or model.args
    vlm_args = SimpleNamespace(**{**vars(args),
                                  "model_type": cfg.text_config.model_type})
    return SimpleNamespace(language_model=SimpleNamespace(
        args=vlm_args, model=model.model, lm_head=model.lm_head))


# Model types whose checkpoints carry their own draft head, and the tokens in
# flight that suit it.
HEAD_K = {"qwen4_exp": 3, "qwen4_moe": 3, "deepseek_v41": 6, "inkling2": 3,
          "inkling2_loop": 4, "mistral_large5": 3}


def checkpoint_head(model_dir) -> str | None:
    """The model directory if its checkpoint carries a draft head this
    module loads (HEAD_K's model types: `mtp.` tensors in the shards, or an
    mtp.safetensors beside them), else None."""
    from pathlib import Path

    root = Path(model_dir)
    try:
        mt = read_config(root).get("model_type")
    except (OSError, ValueError):
        return None
    if mt not in HEAD_K:
        return None
    if (root / "mtp.safetensors").exists():
        return str(root)
    try:
        names = read_weight_map(root)
    except (OSError, KeyError, ValueError):
        return None
    if any(k.startswith("mtp.") or ".mtp." in k for k in names):
        return str(root)
    return None


def default_draft(model_dir, head: str | None = "auto", k: int | None = None):
    """(draft head directory or None, tokens in flight) for a --draft-head and
    --draft-k: "auto" is the checkpoint's own head when it carries one, "none"
    plain decoding, anything else a directory; k defaults to the model type's
    in HEAD_K, else 4."""
    if head == "auto":
        head = checkpoint_head(model_dir)
    elif head == "none":
        head = None
    if not head:
        return None, 0
    try:
        mt = read_config(model_dir).get("model_type")
    except (OSError, ValueError):
        mt = None
    return head, k or HEAD_K.get(mt, 4)


def load_drafter(path: str, model, reader=None):
    """A pipeline drafter for `model` from an mlx-vlm drafter directory, e.g.
    `python -m mlx_vlm.split_mtp --model <checkpoint with its draft head>
    --output <dir> --q-bits 4` (Mistral Large 4's DSpark head). DeepSeek-V4.1,
    Qwen3.8, Qwen4, Inkling 2 and Mistral 5 read their heads from the
    checkpoint: `path` is the model directory (V4.1's streams through
    `reader`, the model's expert reader; Inkling 2's is dense and resident,
    4-bit; Mistral 5's is resident, its experts too)."""
    mt = getattr(getattr(model, "args", None), "model_type", None)
    if mt == "deepseek_v41":
        from .deepseek_v41_dspark import V41DSpark

        return V41DSpark(model, path, reader.index, reader)
    if mt in ("inkling2", "inkling2_loop"):
        from .inkling2_dspark import Inkling2Draft

        return Inkling2Draft(model, path)
    if mt == "qwen4_exp":
        from .qwen4_exp import load_head

        return VlmMtpDrafter(load_head(path, model), model)
    if mt == "mistral_large5":
        from .mistral5 import Mistral5Draft

        return Mistral5Draft(model, path)
    try:
        from mlx_vlm.speculative.drafters import load_drafter as _load
    except ImportError as e:
        raise ImportError("draft heads need mlx-vlm: pip install mlx-vlm") from e
    draft, kind = _load(path)
    if kind == "mtp":
        return VlmMtpDrafter(draft, model)
    if kind != "dflash":
        raise ValueError(f"{path}: an mlx-vlm {kind!r} drafter; the pipeline "
                         f"takes DSpark, DFlash and MTP heads")
    return VlmDrafter(draft, model)
