"""OpenAI-compatible HTTP server for SSD-streamed MoE models.

Wraps stock `mlx_lm.server` (all its flags pass through) but loads the model
with streamlx: trunk resident, experts streamed from SSD on demand.

  streamlx serve <local-model-dir> [--port 8080] \
      [--memory-gib N] [--budget-gib N] [--mlx-cache-gib N|auto] \
      [--kv-cache-dir DIR [--kv-cache-gib N]] \
      [--draft-head DIR|none [--draft-k K]] \
      [--trust-remote-code] [--tokenizer-config key=json ...]

With no options: MLX's memory is kept under 95% of the GPU working set the
system recommends (--memory-gib), the expert pools take what that leaves
(--budget-gib caps them), prompt caches go to ~/.cache/streamlx/kv, and a
checkpoint that carries a supported draft head (Qwen3.8, Qwen4,
DeepSeek-V4.1, Inkling 2, Mistral 5) uses it for greedy decoding.

Use --model NAME=DIR repeatedly to let clients choose a local checkpoint by
name. Only one is loaded at a time, between requests. Requests are handled
sequentially: concurrent batching multiplies the per-step expert working set
and collapses cache hit rates.

MLX's default buffer-cache limit is ~95% of RAM, so freed buffers are
hoarded forever; with most of that wired for Metal, a long agent session
runs the machine out of unpageable memory. --mlx-cache-gib caps the cache
at 2 GiB by default. With auto, the governor lowers that cap only
when it can plan fewer history chunks that read fewer expert bytes, or
when 2 GiB would leave the pools under their floor. It chooses the largest
cap that achieves the fewest chunks (0.5 to 2 GiB in half-GiB steps) at
the start of each request. Without a memory limit it stays at 2 GiB.

--memory-gib (default: 95% of the GPU working set the system recommends; 0:
no limit) keeps MLX's memory (active + buffer cache) under a limit by
resizing the expert pools, never above --budget-gib: before each request,
for the cache it starts from plus what its prompt and max_tokens will add
(at the bytes a token has added so far), with the rest of the peak taken from
earlier requests. A long conversation so gives slots back as its cache
grows, and a short one takes them again. A prompt chunk's prefill needs
working memory of its own, more the longer the chunk (DeepSeek-V4.1: 4 MiB a
token), while the pools sit idle: its experts pass through the sweep's
buffer. So the pools are sized for each chunk as it comes, from what earlier
chunks held a token, and grow back for decoding, which reads again what the
smaller pools dropped. Resizing copies the kept slots (~1 s for 16 GiB) and
does not change outputs; different prefill chunk boundaries can change
rounding and generated text.

Long prefills of models whose attention head size MLX does not fuse by
default (256 in Qwen3.5/3.6) would build heads x queries x keys of scores per
layer, GiBs at coding-agent context lengths: streamlx.attention sends those
calls to MLX's fused kernel where it has one (MLX >= 0.32.2), else runs them
in blocks of query rows, bitwise the unfused output (always on).

Prefill stops where a chat prompt's history ends, before the template's
answer prompt, and the prompt cache stores that point: the next turn repeats
everything before it, so it restores it whole and prefills only what is new
(thinking templates drop a past answer's "<think>", and hybrid caches cannot
trim back to a divergence). Chunks are evened out, at most 1.25x
--prefill-step-size, instead of ending in a small one: each chunk's expert
sweep reads ~every expert.

Chat formats are streamlx.chat_formats': the prompt format and tool calls of
a checkpoint that ships no template (DeepSeek-V4.1), and the reply framing of
a model that writes its own (Inkling 2), which the server sorts into
reasoning, content and tool calls. A past reply's thinking that a client
returns as `reasoning`, the field the server streams it in, reaches the
template as `reasoning_content`, where templates read it.

Prompt caches live on SSD (streamlx.kvcache; --kv-cache-dir, default
~/.cache/streamlx/kv): stored once as segments shared by every request with
the same prefix, so RAM holds only the active request's cache.
--kv-cache-gib bounds the disk use (default half of what is free there, at
most 32; oldest segments go first). A drive other than the model's avoids
sharing its bandwidth with expert reads. Segments are compressed losslessly
(the same rows back, bit for bit): STREAMLX_KV_CODEC=lzbitmap (the default)
stores 13-21% fewer bytes and restores from a drive about a third sooner,
from RAM about as fast; lzfse 19-29% fewer, from RAM slower; none as they
are.

A draft head decodes greedy requests through streamlx.pipeline: K tokens in
flight, so each token's expert reads overlap the others' compute, with plain
decoding's output. For an external head, --draft-head takes an mlx-vlm
drafter directory. Use --draft-head none for plain decoding. Inkling 2
Mini (a looped stack) and any model whose experts are all in memory check
each step's drafts in one forward instead (PipelinedDecoder._mode); the text
can then leave plain decoding's where two tokens are about tied (--draft-head
none keeps plain's). The self-gate's verdict carries across requests.
Requests that sample, process logits or ask for logprobs decode plainly. On a
prompt-cache hit the head's context starts at the tokens this request
prefills: drafts are verified, so that can only cost acceptance, not change
the text.

Drafts by copy (pipeline.Lookup) need no head: where the reply repeats text
of the conversation (a file written out again, a quoted passage, a loop) for
eight tokens, what followed there is drafted, 16 tokens a forward for a model
whose experts are all in memory and for Inkling 2 Mini, as many streams as
--draft-k for a streamed one (eight at most on Inkling 2). A model with no
draft head, or one whose head did not load, gets them too; one whose layers
no adapter splits (Qwen3.5/3.6's hybrid stack, HunYuan) only while its
experts are all in memory, and one whose experts streamlx does not stream
decodes as mlx-lm's. --draft-head none, or STREAMLX_LOOKUP=0 (or off) in the
environment, turns them off.
"""

from __future__ import annotations

import argparse
import collections
import gc
import itertools
import json
import math
import os
import shutil
import sys
import time
import weakref
from http.server import ThreadingHTTPServer

import mlx.core as mx
import mlx_lm.server as srv
from mlx_lm.generate import (
    GenerationResponse,
    generation_stream,
    maybe_quantize_kv_cache,
    wired_limit,
)

from streamlx import attention, chat_formats
from streamlx.integrate import (
    PREFILL_MIN,
    PREFILL_TOKEN_BYTES,
    aggregate_stats,
    budget_within,
    memory_limit,
    pool_bytes,
    pool_floor,
    prefill_chunks,
    resize_pools,
)
from streamlx.kvcache import PagedPromptCache, settled_bytes, stored_bytes
from streamlx.session import PREFILL_STEP, _close_all, load_session, prefill_prompt

_CFG = {"models": {}, "model_args": {}, "template_args": {}, "memory": {},
        "trust": False, "tokenizer_config": {}, "draft_head": "auto", "draft_k": None}
_STATE = {"pools": None, "reader": None}


_orig_sampler = srv._make_sampler


def _recording_sampler(args, tokenizer):
    # What the request asked for: stream_generate only gets the closures.
    _STATE["args"] = args
    # Thinking settings can change the generation prompt even on the same
    # model. Match the template arguments mlx-lm used for this request.
    template = args.chat_template_kwargs or {}
    if template != _STATE.get("suffix_args"):
        suffix = chat_formats.generation_suffix(tokenizer, template)
        if suffix and suffix != _STATE.get("suffix"):
            print(f"[streamlx] history ends before "
                  f"{tokenizer.decode(suffix)!r}", file=sys.stderr)
        _STATE.update(suffix=suffix, suffix_args=template)
    sampler = _orig_sampler(args, tokenizer)
    picked = _STATE["picked"] = collections.deque(maxlen=8)

    def sample(logprobs):
        """The request's sampler, the chosen token's log-probability
        computed with it: the step that evaluates the token evaluates it too
        (_HostLogprobs reads it for the server)."""
        y = sampler(logprobs)
        if logprobs.ndim != 2 or y.ndim != 1:
            return y
        lp = mx.take_along_axis(logprobs, y[:, None], axis=-1)
        y = mx.depends(y, lp)
        picked.append((y, lp))
        return y

    return sample


srv._make_sampler = _recording_sampler


def _reasoning_back(fn):
    """A client returns a past reply's thinking in the field the server
    streamed it in, `reasoning` (pi does); chat templates (Qwen3.x, Inkling 2)
    read it from `reasoning_content`. Without this a thinking model's earlier
    reasoning drops out of its history, and the next prompt no longer extends
    the stored reply, so the reply is prefilled again."""
    def wrapped(messages, *args, **kwargs):
        for m in messages:
            if (isinstance(m, dict) and m.get("role") == "assistant"
                    and m.get("reasoning") and not m.get("reasoning_content")):
                m["reasoning_content"] = m["reasoning"]
        return fn(messages, *args, **kwargs)
    return wrapped


srv.process_message_content = _reasoning_back(srv.process_message_content)


_CACHE_MAX = 2 * 2**30    # default freed-buffer allowance, also the auto ceiling
_CACHE_STEP = 2**29       # half-GiB steps for the automatic cap
_MARGIN = 2**28   # --memory-gib keeps this much of its limit free,
_HYST = 2**28     # shrinks the pools when they pass it by this much
_GROW = 2**30     # and grows them back when this much is free


def _cache_bytes(cache) -> int:
    try:
        return sum(c.nbytes for c in cache or ())
    except Exception:  # noqa: BLE001 — a cache type without nbytes
        return 0


def _grown_bytes(cache) -> int:
    """_cache_bytes with each layer as it stands after its next token
    (settled_bytes): a window (a rotating cache) after a prompt chunk also
    holds the chunk, for the chunk's own attention, until then."""
    try:
        return sum(settled_bytes(c) for c in cache or ())
    except Exception:  # noqa: BLE001 — a cache type without nbytes
        return 0


class MemoryGovernor:
    """Keeps MLX memory under --memory-gib by sizing expert pools and prefill
    chunks from online measurements of decoding footprint, KV growth per token,
    and per-chunk prefill working memory.

    A request's peak is the pools, the cache (the one the request starts from
    plus the bytes a token has added so far times the tokens to come), what
    decoding holds besides (trunk, draft head, working set: the most earlier
    requests measured) and, while a prompt chunk is prefilled, that chunk's
    working memory, which grows with its length. The pools sit idle while a
    chunk's experts pass through the sweep's buffer, so they are sized for the
    first chunk before the request (on_request), for each later one after the
    chunk before it (on_chunk), and for decoding once the prompt is in. The
    chunks are planned in on_request too (plan_chunks), so the first one sized
    for is the first one prefilled."""

    def __init__(self, *, memory_bytes: int = 0,
                 budget_bytes: int | None = None,
                 mlx_cache_bytes: int | None = _CACHE_MAX,
                 margin: int = _MARGIN, hyst: int = _HYST, grow: int = _GROW):
        self.memory_bytes = memory_bytes
        self.budget_bytes = budget_bytes
        # Load under the usual cap. Auto sizing needs the resident model.
        self.auto_cache = mlx_cache_bytes is None
        self.mlx_cache_bytes = (_CACHE_MAX if mlx_cache_bytes is None
                                else mlx_cache_bytes)
        self.margin = margin
        self.hyst = hyst
        self.grow = grow
        self.F: float | None = None      # max decoding peak above pools+cache
        self.slope: float | None = None  # max settled cache bytes per token
        self.pre: float | None = None    # max prefill working bytes per token
        self.base: float = 0.0
        self.rest: float = 0.0
        self.gb0: int = 0
        self.peak_rest: float = 0.0
        self.peak_all: int = 0
        self.to_come: int = 0
        self.plan: list[int] | None = None

    def initial_budget(self, pools: dict) -> tuple[int, int]:
        """Compute (max_budget_bytes, starting_pool_bytes) after trunk + head
        load without committing self.budget_bytes until setup succeeds."""
        if self.budget_bytes is None:
            lim = self.memory_bytes
            max_budget = (budget_within(lim - self.margin, pools)
                          if lim else 8 * 2**30)
            start = (max_budget - self.mlx_cache_bytes - 2 * 2**30
                     if lim else max_budget)
        else:
            max_budget = start = self.budget_bytes
        return max_budget, max(start, 2**30)

    def fit_pools(self, pools: dict, target: float, why: str) -> None:
        """Resize the trunk expert pools to `target` bytes in all, at most
        budget_bytes (--budget-gib): down by `hyst` or more, up by `grow` or
        more (a resize copies every kept slot, ~1 s for 16 GiB), and up by any
        amount that lets the pools hold every expert again: a model that fits
        decodes from memory only while they do (no host sync a layer, plain
        steps run ahead), and a prompt chunk that took less than `grow` from
        them would otherwise leave it reading from the drive for good."""
        if not pools:
            return
        have = pool_bytes(pools)
        if self.budget_bytes is not None:
            target = min(target, self.budget_bytes)
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        whole = have < every <= target
        sliced = any(p._sliced for p in pools.values())
        if not (have - target >= self.hyst or target - have >= self.grow
                or whole or sliced):
            return
        t0 = time.perf_counter()
        got = resize_pools(pools, max(target, 0))
        if got != have:   # (pools that hold every expert have nothing to grow)
            print(f"[streamlx] memory: pools {have / 2**30:.1f} -> "
                  f"{got / 2**30:.1f} GiB ({why}; "
                  f"{time.perf_counter() - t0:.1f}s)", file=sys.stderr)

    def _available(self, cb: int, tokens: int) -> float:
        """Space for expert pools, prefill work and reusable MLX buffers."""
        return (self.memory_bytes - self.margin - self.rest - cb
                - (self.slope or 0) * tokens)

    def _chunk_limit(self, room: float) -> int:
        return max(PREFILL_MIN, int(room / (self.pre or PREFILL_TOKEN_BYTES)))

    def _cache_target(self, pools: dict, cb: int, tokens: int, cut: int,
                      step: int) -> int:
        """The buffer allowance for a request: of the caps that leave the
        pools their floor beside the first history chunk (so the projected
        peak fits the limit; the smallest cap when none does), the largest
        with the fewest chunks, unless those chunks would not read fewer
        expert bytes than the largest such cap's (pools that hold every
        expert through more, shorter chunks read none)."""
        if not pools:
            return _CACHE_MAX
        avail = self._available(cb, tokens)
        floor = pool_floor(pools)
        rate = self.pre or PREFILL_TOKEN_BYTES
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        most = every if self.budget_bytes is None else min(every,
                                                           self.budget_bytes)

        def plan(cap):
            sizes = (prefill_chunks(cut, step,
                                    self._chunk_limit(avail - floor - cap))
                     if cut > 0 else [])
            first = sizes[0] if sizes else 0
            # the pools beside the first chunk (pools_for); each chunk reads
            # the experts they do not hold
            pooled = avail - cap - (rate * first if first >= PREFILL_MIN
                                    else 0)
            reads = len(sizes) * max(0.0, every - min(pooled, most))
            return len(sizes), pooled >= floor, reads

        # Descending so a tie keeps the larger cache. Only the chosen cap
        # reaches MLX, and it remains fixed through the rest of the request.
        plans = {cap: plan(cap) for cap in range(_CACHE_MAX, 0, -_CACHE_STEP)}
        fits = [cap for cap, (_, ok, _) in plans.items() if ok]
        if not fits:
            return _CACHE_STEP
        best = min(fits, key=lambda cap: plans[cap][0])
        return best if plans[best][2] < plans[fits[0]][2] else fits[0]

    def _set_cache(self, target: int) -> None:
        if target == self.mlx_cache_bytes:
            return
        mx.set_cache_limit(target)
        if target < self.mlx_cache_bytes:
            # Release buffers retained under the old cap before growing pools.
            mx.clear_cache()
        self.mlx_cache_bytes = target
        print(f"[streamlx] memory: MLX buffer cache {target / 2**30:.1f} GiB"
              " (auto)", file=sys.stderr)

    def pools_for(self, cb: int, tokens: int, chunk: int = 0) -> float:
        """The pool bytes that keep a peak under --memory-gib: with a cache of
        cb bytes, `tokens` more to come and, for chunk >= PREFILL_MIN, a prompt
        chunk of that many tokens in prefill."""
        pre = 0.0
        if chunk >= PREFILL_MIN:
            pre = (PREFILL_TOKEN_BYTES if self.pre is None else self.pre) * chunk
        return self._available(cb, tokens) - self.mlx_cache_bytes - pre

    def most_tokens(self, pools: dict, cb: int, tokens: int) -> int:
        """The longest prompt chunk whose working memory fits what
        --memory-gib leaves with a cache of cb bytes, `tokens` more to come and
        the pools at their smallest (DeepSeek-V4.1 on a 32 GB Mac: ~1.9K
        tokens)."""
        room = self.pools_for(cb, tokens) - pool_floor(pools)
        return self._chunk_limit(room)

    def plan_chunks(self, pools: dict, cut: int, total_tokens: int,
                    cb: int, step: int) -> list[int]:
        """The chunks _prefill_history prefills the request's history in:
        --prefill-step-size chunks evened out, under --memory-gib none longer
        than most_tokens allows (on_chunk plans the rest again from what the
        chunks before measured)."""
        if cut < 1:
            return []
        most = (self.most_tokens(pools, cb, total_tokens + self.to_come)
                if self.memory_bytes else 0)
        return prefill_chunks(cut, step, most)

    def reset_peak(self) -> None:
        """Start a new peak measurement, keeping the request's highest so far
        for its summary line."""
        self.peak_all = max(self.peak_all, attention.peak_memory())
        attention.reset_peak_memory()

    def mark_decode(self, pools: dict, cache) -> None:
        """Record decoding's peak above its pools and cache so far."""
        rest = (attention.peak_memory() - pool_bytes(pools)
                - _cache_bytes(cache))
        self.peak_rest = max(self.peak_rest, rest)

    def measure_slope(self, gb: int, n_tokens: int) -> None:
        """The cache bytes a token adds (_grown_bytes), from a request that
        continued a cache (one that starts empty also allocates fixed state,
        e.g. recurrent layers') over at least 256 tokens."""
        if self.gb0 > 0 and n_tokens >= 256 and gb > self.gb0:
            self.slope = max(self.slope or 0.0, (gb - self.gb0) / n_tokens)

    def on_request(self, pools: dict, kwargs: dict, cut: int) -> None:
        """--memory-gib, before a request: plan the history's chunks and size
        the pools for the first, so the request's peak should stay under the
        limit (see the class docstring)."""
        attention.reset_peak_memory()
        self.peak_all = 0
        prompt = kwargs.get("prompt")
        cache = kwargs.get("prompt_cache")
        step = kwargs.get("prefill_step_size", PREFILL_STEP)
        n_prompt = len(prompt) if isinstance(prompt, list) else 0
        if not self.memory_bytes:
            self.plan = self.plan_chunks(pools, cut, n_prompt, 0, step)
            return
        cb = _cache_bytes(cache)
        self.base = mx.get_active_memory() - cb - pool_bytes(pools)
        # decoding's share; on the first request what is resident now plus
        # 2 GiB
        self.rest = self.F if self.F is not None else self.base + 2 * 2**30
        self.gb0, self.peak_rest = _grown_bytes(cache), 0.0
        self.to_come = max(0, kwargs.get("max_tokens", 256))
        if self.auto_cache:
            self._set_cache(self._cache_target(
                pools, cb, n_prompt + self.to_come, cut, step))
        sizes = self.plan = self.plan_chunks(pools, cut, n_prompt, cb, step)
        chunk = sizes[0] if sizes else 0
        self.fit_pools(pools,
                       self.pools_for(cb, n_prompt + self.to_come, chunk),
                       f"a prompt chunk of {chunk} tokens"
                       if chunk >= PREFILL_MIN else "decoding")
        self.reset_peak()

    def on_chunk(self, pools: dict, cache, done: int, n: int,
                 later: list[int], left: int, step: int) -> list[int]:
        """--memory-gib after a prefill chunk of n tokens, before the chunks
        `later`; returns the chunks to run instead. The chunk's working memory
        a token is what its peak held above the pools, the cache and what the
        request found resident; the most over chunks is kept, and the later
        chunks are planned again with it (fewer when it is below the first
        chunk's estimate, more when above). Then the pools are sized for the
        next chunk, or after the last one for decoding: they grow back, and
        decoding reads again what the smaller pools dropped."""
        if not self.memory_bytes:
            return later
        cb = _cache_bytes(cache)
        self.measure_slope(_grown_bytes(cache), done)
        # Even splitting can turn a 256-token ceiling into six 229-token
        # chunks. Learn from the first split too, or every chunk will use
        # the cold estimate. Ignore short tools and explicit tiny steps.
        remaining = sum(later)
        first_split = (self.auto_cache and self.pre is None and remaining > 0
                       and step >= PREFILL_MIN and n + remaining >= PREFILL_MIN)
        if n >= PREFILL_MIN or first_split:
            # Above what the request found resident, not decoding's share F:
            # F also holds decoding's own buffers, and a rate taken above it
            # undercounts every longer chunk, most from a short sample.
            held = (attention.peak_memory() - cb - pool_bytes(pools)
                    - self.base)
            # A chunk that held nothing says nothing of a longer one;
            # learning 0 would size the pools as if the next chunk needed no
            # memory.
            if held > 0:
                self.pre = max(self.pre or 0.0, held / n)
        if later:
            later = prefill_chunks(
                remaining, step,
                self.most_tokens(pools, cb, left + self.to_come))
        nxt = later[0] if later else 0
        self.fit_pools(pools, self.pools_for(cb, left + self.to_come, nxt),
                       f"a prompt chunk of {nxt} tokens"
                       if nxt >= PREFILL_MIN else "decoding")
        self.reset_peak()
        if not nxt:
            self.peak_rest = 0.0
        return later

    def on_done(self, pools: dict, cache, n_tokens: int) -> None:
        """After a request: the bytes a token adds to the cache and decoding's
        peak above pools and cache (kept as the maximum over requests)."""
        if not self.memory_bytes:
            return
        self.measure_slope(_grown_bytes(cache), n_tokens)
        self.mark_decode(pools, cache)
        self.F = max(self.F or 0.0, self.peak_rest)

    def request_peak(self) -> int:
        return max(self.peak_all, attention.peak_memory())


_GOV = MemoryGovernor()


def _history_cut(prompt) -> int:
    """Where the prompt's history ends (_prefill_history): before the
    generation suffix the chat template appends, else one token short."""
    if not isinstance(prompt, list):
        return 0
    sfx = _STATE.get("suffix") or []
    return len(prompt) - (len(sfx) if sfx and prompt[-len(sfx):] == sfx
                          else 1)


def _prefill_history(kwargs: dict, adapter=None) -> int:
    """Prefill the request's uncached prompt up to where its history ends,
    store the cache there and leave the rest to stream_generate (updates
    kwargs); returns the tokens prefilled here. With a pipeline adapter the
    draft head gets each chunk's context.

    The history ends before the tokens the chat template appends to ask for
    an answer. The next turn's prompt repeats this one up to there but not
    always beyond (a thinking template renders a past answer without the
    "<think>" it was prompted with), and hybrid caches (recurrent state,
    rotating KV) cannot trim back, so a cache stored any later is of no use
    to it. Stored there (a segment of the SSD prompt cache), the next turn
    restores it and prefills only its new tokens. Prompts without
    that suffix stop one token short of their end.
    """
    prompt, cache, model = (kwargs.get(k)
                            for k in ("prompt", "prompt_cache", "model"))
    if cache is None or model is None or not isinstance(prompt, list):
        return 0
    cut = _history_cut(prompt)
    if cut < 1:
        return 0
    step = kwargs.get("prefill_step_size", PREFILL_STEP)
    sizes, _GOV.plan = _GOV.plan, None
    if not sizes or sum(sizes) != cut:   # (a request on_request missed)
        sizes = prefill_chunks(cut, step)
    pools = _STATE["pools"] or {}
    paged = _STATE.get("paged")
    base = paged.last[0] if paged is not None else 0
    cb = kwargs.get("prompt_progress_callback") or (lambda *_: None)
    stream = kwargs.get("stream", generation_stream)
    kv_start = kwargs.get("quantized_kv_start", 0)
    kv_gs = kwargs.get("kv_group_size", 64)
    kv_bits = kwargs.get("kv_bits")
    cb(0, len(prompt))

    def quantize_kv(c):
        maybe_quantize_kv_cache(c, kv_start, kv_gs, kv_bits)

    def after_chunk(done, n, later):
        if paged is not None:
            paged.save_progress(base + done, cache)
        cb(done, len(prompt))
        mx.clear_cache()
        return _GOV.on_chunk(pools, cache, done, n, later,
                             len(prompt) - done, step)

    with wired_limit(model, [stream]), mx.stream(stream):
        prefill_prompt(model, cache, prompt, sizes, adapter=adapter,
                       before_eval=quantize_kv, after_chunk=after_chunk)
    kwargs["prompt"] = prompt[cut:]
    kwargs["prompt_progress_callback"] = lambda p, t: cb(cut + p, cut + t)
    return cut


def _pipelined_decoder(kwargs: dict):
    """The decoder if it can serve this request: greedy, nothing processing
    the logits and no logprobs (its streams keep only the argmax)."""
    args = _STATE.pop("args", None)
    if (_STATE.get("decoder") is None or args is None
            or args.sampling.temperature != 0 or args.logprobs
            or args.top_logprobs > 0 or kwargs.get("logits_processors")
            or kwargs.get("input_embeddings") is not None
            or kwargs.get("kv_bits") is not None
            or not isinstance(kwargs.get("prompt"), list)):
        return None
    return _STATE["decoder"]


class _NoLogprobs:
    """A pipelined response's logprobs: no request that reads them gets here,
    the server only looks up the token's."""

    def __getitem__(self, _token):
        return mx.array(0.0)


class _HostLogprobs:
    """A plain step's log-probabilities as mlx-lm's server reads them. It
    takes the chosen token's for every token (`logprobs[token].item()`), and
    as a new MLX op that read is handed to the GPU behind the next token's
    step, already queued (generate_step runs one ahead), and waits for it:
    the server then decodes at the rate of steps run in turn (a model in
    memory lost a tenth to it). The request's sampler computed that value
    in the token's own step (_recording_sampler), so it is at hand. Any
    other use (a request's top logprobs) gets the array."""

    def __init__(self, arr: mx.array, token: int, picked):
        self._arr, self._token, self._picked = arr, token, picked

    def __getitem__(self, token):
        y, lp = self._picked
        if (isinstance(token, int) and token == self._token
                and y.size == 1 and y.item() == token):
            return lp
        return self._arr[token]

    def __neg__(self):
        return -self._arr

    def __getattr__(self, name):
        return getattr(self._arr, name)


def _host_logprobs(responses):
    """stream_generate's responses, each token's log-probability the one its
    step computed (in order: generate_step samples one token ahead of the
    one it yields)."""
    picked = _STATE.get("picked")
    for r in responses:
        if picked and isinstance(r.logprobs, mx.array):
            r.logprobs = _HostLogprobs(r.logprobs, r.token, picked.popleft())
        yield r


def _pipelined(dec, kwargs: dict):
    """stream_generate's responses from the pipelined decoder, for the prompt
    tokens _prefill_history left."""
    ad, model = dec.ad, kwargs["model"]
    tokenizer, cache = kwargs["tokenizer"], kwargs["prompt_cache"]
    prompt = kwargs["prompt"]
    stream = kwargs.get("stream", generation_stream)
    max_tokens = kwargs.get("max_tokens", 256)
    cb = kwargs.get("prompt_progress_callback") or (lambda *_: None)
    eos = set(tokenizer.eos_token_ids)
    detok = tokenizer.detokenizer
    detok.reset()
    with wired_limit(model, [stream]), mx.stream(stream):
        tic = time.perf_counter()
        cb(0, len(prompt))
        # the prompt as stock's generate_step runs it: all but the last token
        # in prefill-size chunks, then the last alone (a model can compute a
        # token differently in a chunk than alone, so this keeps plain's text)
        step = kwargs.get("prefill_step_size", PREFILL_STEP)
        tail = len(prompt) - 1
        sizes = [min(step, tail - i) for i in range(0, tail, step)] + [1]
        def on_progress(done, _n, _l):
            cb(done, len(prompt))

        _, first, last_row = prefill_prompt(
            model, cache, prompt, sizes, adapter=ad, eval_last=True,
            after_chunk=on_progress)
        token = first
        dec.cache = ad.views(cache)
        prompt_tps = len(prompt) / (time.perf_counter() - tic)
        tic = time.perf_counter()
        n = 0

        def response(finish_reason=None):
            return GenerationResponse(
                text=detok.last_segment, token=token, logprobs=_NoLogprobs(),
                from_draft=False, prompt_tokens=len(prompt),
                prompt_tps=prompt_tps, generation_tokens=n,
                generation_tps=n / (time.perf_counter() - tic),
                peak_memory=attention.peak_memory() / 1e9,
                finish_reason=finish_reason)

        start = ad.offset(dec.cache)
        # drafts by copy read the whole conversation: the request's tokens
        # as the prompt cache saw them (this prompt is what it did not hold)
        paged = _STATE.get("paged")
        whole = paged.request_tokens() if paged is not None else None
        if not whole or whole[-len(prompt):] != list(prompt):
            whole = prompt
        later = dec.decode(first, last_row,
                           start, max_tokens if max_tokens > 0 else 2**62,
                           stop=eos, context=whole)

        def end():
            # Stock's cache ends after the last token: the next turn restores
            # it there and prefills from the same token, so its text is
            # plain's. If no stream ran that token, run it here.
            later.close()
            if ad.offset(dec.cache) < start + n:
                ad.plain(token, dec.cache)
                mx.eval([c.state for c in cache])
            # the decoder outlives the request: its cache must not, or the
            # next request's restore and prefill run beside it, and the
            # memory governor counts it in theirs
            dec.cache = []

        try:
            for token in itertools.chain((first,), later):
                n += 1
                if token in eos:
                    break
                detok.add_token(token)
                if n == max_tokens:
                    break
                yield response()
        except GeneratorExit:
            end()
            raise
        end()
        detok.finalize()
        yield response("stop" if token in eos else "length")


def _instrumented(fn):
    """Run the request's history prefill (_prefill_history), then the
    wrapped stream_generate; log a summary line (prefill/decode tok/s, miss
    rate, bytes read, KV restored, peak memory) once it finishes."""
    def gen(*args, **kwargs):
        pools, reader = _STATE["pools"], _STATE["reader"]
        base = aggregate_stats(pools) if pools is not None else None
        r0 = reader.bytes_read if reader else 0
        _GOV.on_request(pools or {}, kwargs, _history_cut(kwargs.get("prompt")))
        paged = _STATE.get("paged")
        dec = _pipelined_decoder(kwargs)
        if dec is not None:
            dec.ad.reset_drafter()
            drafted = dec.draft_ok, dec.draft_tried
        t0 = time.perf_counter()
        pre = _prefill_history(kwargs, dec.ad if dec is not None else None)
        t_pre = time.perf_counter() - t0
        last = None
        try:
            for last in (_pipelined(dec, kwargs) if dec is not None
                         else _host_logprobs(fn(*args, **kwargs))):
                yield last
        finally:
            # The server breaks out of its loop on stop conditions, which
            # closes this generator instead of exhausting it — log either way.
            if last is not None:
                _GOV.on_done(pools or {}, kwargs.get("prompt_cache"),
                             pre + last.prompt_tokens + last.generation_tokens)
                n = pre + last.prompt_tokens
                t = t_pre + last.prompt_tokens / last.prompt_tps
                msg = (f"[streamlx] prefill {n} tok @ {n / t:.1f} tok/s | "
                       f"decode {last.generation_tokens} tok")
                if last.generation_tokens >= 2:  # rate meaningless below
                    msg += f" @ {last.generation_tps:.1f} tok/s"
                if base is not None:
                    s = aggregate_stats(pools)
                    acc = ((s["hits"] - base["hits"])
                           + (s["misses"] - base["misses"]))
                    if acc:
                        miss = (s["misses"] - base["misses"]) / acc
                        msg += f" | miss {miss * 100:.1f}%"
                if reader:
                    msg += f" | {(reader.bytes_read - r0) / 1e9:.1f} GB read"
                if paged is not None:
                    msg += (f" | kv: {paged.last[0]} of {paged.last[1]} tok "
                            f"from SSD, {paged.nbytes / 1e9:.1f} GB stored")
                if dec is not None and (dec.ad.drafter is not None
                                        or dec.draft_tried > drafted[1]):
                    msg += (f" | drafts {dec.draft_ok - drafted[0]}/"
                            f"{dec.draft_tried - drafted[1]}")
                    if dec.lookup is not None and dec.lookup.proposed:
                        msg += (f" ({dec.lookup.kept}/{dec.lookup.proposed} "
                                "by copy)")
                    if dec.self_gate:
                        msg += f", gate {'on' if dec.drafting else 'off'}"
                peak = _GOV.request_peak()
                msg += f" | peak {peak / 2**30:.1f} GiB"
                if _GOV.memory_bytes:
                    pb = pool_bytes(_STATE["pools"])
                    msg += f", pools {pb / 2**30:.1f} GiB"
                print(msg, file=sys.stderr)
    return gen


srv.stream_generate = _instrumented(srv.stream_generate)


def _model_name(name: str) -> str:
    models = _CFG["models"]
    return next(iter(models)) if models and name == "default_model" else name


def _update_template_args(args: dict, overrides: dict) -> None:
    # Replace the pair so a default like enable_thinking=False cannot
    # contradict a later request for "high".
    if "enable_thinking" in overrides or "reasoning_effort" in overrides:
        args.pop("enable_thinking", None)
        args.pop("reasoning_effort", None)
    args.update(overrides)


def _template_kwargs(name: str, body: dict) -> dict:
    """Resolve the chat template once per request, including its thinking mode."""
    overrides = body.get("chat_template_kwargs")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("chat_template_kwargs must be an object")
    args = _CFG["template_args"].copy()
    _update_template_args(args, _CFG["model_args"].get(_model_name(name), {}))
    if (effort := body.get("reasoning_effort")) is not None:
        _update_template_args(args, {"reasoning_effort": effort})
    _update_template_args(args, overrides or {})
    # mlx-lm otherwise supplies enable_thinking=True even for Qwen4's "off".
    if args.get("reasoning_effort") in ("off", "none", 0):
        args.setdefault("enable_thinking", False)
    return args


class _Handler(srv.APIHandler):
    def handle_models_request(self):
        if not _CFG["models"]:
            return super().handle_models_request()
        name = self.path.split("?", 1)[0].removeprefix("/v1/models").lstrip("/")
        data = [{"id": key, "object": "model", "created": self.created}
                for key in _CFG["models"] if not name or key == name]
        self._set_completion_headers(200)
        self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": data}).encode())

    def validate_model_parameters(self):
        super().validate_model_parameters()
        self.chat_template_kwargs = _template_kwargs(self.requested_model, self.body)


_orig_http_server = srv._run_http_server


def _run_http_server(host, port, response_generator,
                     server_class=ThreadingHTTPServer, handler_class=None):
    # Use our handler whether or not mlx-lm's run() forwards its default.
    return _orig_http_server(host, port, response_generator,
                             server_class=server_class, handler_class=_Handler)


class StreamingModelProvider(srv.ModelProvider):
    def load(self, model_path, adapter_path=None, draft_model_path=None):
        if _CFG["models"]:
            name = _model_name(model_path)
            if name not in _CFG["models"]:
                raise ValueError(f"Unknown model: {name}")
            super().load(_CFG["models"][name], adapter_path, draft_model_path)
            # mlx-lm's loop keeps these two locals until the next load
            # returns. Its sequential path uses the provider's attributes.
            return weakref.proxy(self.model), weakref.proxy(self.tokenizer)
        # Single-model server: clients send arbitrary model names in the
        # request body (opencode, most OpenAI SDKs). Treat any requested name
        # as an alias of the model loaded at startup; the stock provider
        # would try to resolve it as a new path/repo and hit the HF hub.
        if self.model is not None:
            return self.model, self.tokenizer
        return super().load(model_path, adapter_path, draft_model_path)

    def reset(self):
        global _GOV
        if self.model is not None:
            paged = _STATE.get("paged")
            if paged is not None:
                paged.reset()
            mx.synchronize()
            _close_all(_STATE.get("decoder"), getattr(self, "_session", None))
            self._session = None
            _STATE.clear()
            _STATE.update(paged=paged, pools=None, reader=None)
            _GOV = MemoryGovernor(**_CFG["memory"])
            mx.set_cache_limit(_GOV.mlx_cache_bytes)
        super().reset()
        gc.collect()
        mx.clear_cache()

    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        if adapter_path is not None or draft_model_path is not None:
            raise ValueError("adapters/draft models not supported with "
                             "expert streaming")
        # A removable drive may have gone away since startup.
        if _CFG["models"]:
            if not os.path.isdir(model_path):
                raise ValueError(f"no checkpoint directory at {model_path}")
            self.reset()
            print(f"[streamlx] loading {model_path}", file=sys.stderr)
        auto = _GOV.budget_bytes is None
        # (an automatic budget is set below, once what else is resident is
        # known: the pools start small)
        sess = load_session(
            str(model_path), 2**30 if auto else _GOV.budget_bytes,
            draft_head=_CFG["draft_head"], draft_k=_CFG["draft_k"],
            trust_remote_code=_CFG["trust"],
            tokenizer_config=_CFG["tokenizer_config"])
        dec = None
        try:
            model, tokenizer, pools = sess.model, sess.tokenizer, sess.pools
            if sess.adapter is not None and pools:
                from streamlx.pipeline import PipelinedDecoder

                dec = PipelinedDecoder(
                    sess.adapter, pools, [], k_max=sess.draft_k,
                    plain_fn=sess.adapter.plain)
            # with an automatic budget, what the memory limit leaves beside the
            # trunk and the head is the most the pools may take; they start at
            # what the first request's estimate would give them (on_request)
            max_budget, start = _GOV.initial_budget(pools)
            t1 = time.perf_counter()
            got = resize_pools(pools, start)
            slots = sum(p.n_slots for p in pools.values())
            whole = all(p.n_slots == p.n_experts for p in pools.values())
            print(f"[streamlx] expert pools: {slots} slots, {got / 2**30:.1f} GiB"
                  f" (at most {max_budget / 2**30:.1f})"
                  + (f"; every expert read in {time.perf_counter() - t1:.1f}s"
                     if whole else ""), file=sys.stderr)

            if (self.cli_args.use_default_chat_template
                    and tokenizer.chat_template is None):
                tokenizer.chat_template = tokenizer.default_chat_template
            if chat_formats.reply_framing(tokenizer):
                print("[streamlx] reply framing from the checkpoint's "
                      "response_template", file=sys.stderr)
            if chat_formats.think_markers(tokenizer):
                print("[streamlx] reasoning between [THINK] and [/THINK]",
                      file=sys.stderr)
        except BaseException:
            _close_all(dec, sess)
            raise

        _STATE["pools"], _STATE["reader"] = pools, sess.reader
        _STATE["decoder"] = dec
        _GOV.budget_bytes = max_budget
        self._session = sess
        self.model_key = (model_path, adapter_path, draft_model_path)
        self.model = model
        self.tokenizer = tokenizer
        self.is_batchable = False  # batch-1 by design


def _kv_budget(kv_dir: str) -> int:
    """--kv-cache-gib's default: half of the space the prompt caches could
    have there (what the volume has free and what they hold already), at
    most 32 GiB."""
    room = shutil.disk_usage(kv_dir).free + stored_bytes(kv_dir)
    return int(min(32 * 2**30, room / 2))


def _mlx_cache_bytes(value: str) -> int | None:
    if value == "auto":
        return None
    try:
        size = float(value) * 2**30
        if size >= 0 and math.isfinite(size):
            return int(size)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected auto or a nonnegative GiB limit")


def _models(specs, template_args):
    """Keep the original single-directory mode unless a name or a second
    checkpoint was supplied. Named models load on the first request."""
    from streamlx.integrate import _checkpoint_loader

    models, defaults = {}, {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or os.path.isdir(os.path.expanduser(spec)):
            name, path = None, spec
        path = os.path.expanduser(path)
        if not os.path.isdir(path):
            raise ValueError(f"no checkpoint directory at {path}")
        _checkpoint_loader(path)
        if name is None:
            if len(specs) == 1 and not template_args:
                return path, {}, {}
            name = os.path.basename(os.path.abspath(path))
        if not name.strip() or name == "default_model" or name in models:
            raise ValueError(f"invalid or duplicate model name: {name!r}")
        models[name] = os.path.abspath(path)
    for spec in template_args:
        name, sep, raw = spec.partition("=")
        if not sep:
            raise ValueError("--model-args expects NAME=JSON")
        if name not in models:
            raise ValueError(f"--model-args: unknown model {name!r}")
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"--model-args: invalid JSON for {name!r}: {e}") from None
        if not isinstance(args, dict):
            raise ValueError("--model-args expects NAME=JSON with a JSON object")
        _update_template_args(defaults.setdefault(name, {}), args)
    return None, models, defaults


def main() -> None:
    global _GOV
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--model", action="append", default=[], metavar="[NAME=]DIR",
                    help="local checkpoint, repeat to switch by request model "
                         "(first is default, names default to directory names)")
    ap.add_argument("--model-args", action="append", default=[], metavar="NAME=JSON",
                    help="chat template defaults for this model, repeatable")
    # Listed in mlx-lm's help. Merge it here so requests can replace both
    # thinking settings before the template sees them.
    ap.add_argument("--chat-template-args", type=json.loads, default={},
                    help=argparse.SUPPRESS)
    ap.add_argument("--budget-gib", type=float, default=None,
                    help="most RAM the expert pools take (default: what "
                         "--memory-gib leaves; 8 without a limit)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--tokenizer-config", action="append", default=[],
                    metavar="KEY=JSON",
                    help="extra tokenizer kwarg, repeatable "
                         "(e.g. fix_mistral_regex=true)")
    ap.add_argument("--mlx-cache-gib", type=_mlx_cache_bytes, default=_CACHE_MAX,
                    metavar="N|auto", dest="mlx_cache_bytes",
                    help="GiB for MLX's freed buffers (default 2). With auto, "
                         "lower the cap to as little as 0.5 GiB when this "
                         "reduces the planned prefill chunk count.")
    ap.add_argument("--kv-cache-dir", default="~/.cache/streamlx/kv",
                    help="prompt caches on SSD in this directory (default "
                         "~/.cache/streamlx/kv)")
    ap.add_argument("--kv-cache-gib", type=float, default=None,
                    help="disk space for --kv-cache-dir, every model's "
                         "caches there together (default: half of what is "
                         "free there and what they hold, at most 32)")
    ap.add_argument("--draft-head", default="auto",
                    help="draft head directory for greedy requests, auto "
                         "(use the checkpoint's supported head by default) "
                         "or none (disable all drafts, including lookup)")
    ap.add_argument("--draft-k", type=int, default=None,
                    help="tokens in flight with a draft head (default: 3 "
                         "for Qwen3.8, Qwen4, Inkling 2 and Mistral 5, 6 for "
                         "DeepSeek-V4.1, else 4)")
    ap.add_argument("--memory-gib", type=float, default=None,
                    help="keep MLX's memory (active + buffer cache) under "
                         "this by resizing the expert pools (at most "
                         "--budget-gib): for each prompt chunk, then for "
                         "decoding. Default: 95%% of the GPU working set the "
                         "system recommends; 0: no limit")
    ours, rest = ap.parse_known_args()
    if {"-h", "--help"} & set(rest):   # ours, then mlx_lm.server's own
        print("streamlx serve DIR | --model NAME=DIR ... [options]\n\nstreamlx options:")
        print(ap.format_help().split("options:", 1)[-1].rstrip())
        print("\nmlx_lm.server options:\n", flush=True)
        sys.argv = [sys.argv[0]] + rest
        srv.main()
    try:
        model, models, defaults = _models(ours.model, ours.model_args)
    except (ValueError, ImportError) as e:
        raise SystemExit(f"streamlx serve: {e}") from None
    if model:
        rest += ["--model", model]
    if not isinstance(ours.chat_template_args, dict):
        ap.error("--chat-template-args expects a JSON object")
    _CFG.update(models=models, model_args=defaults,
                template_args=ours.chat_template_args)
    _CFG["memory"] = dict(
        memory_bytes=(memory_limit() if ours.memory_gib is None
                      else int(ours.memory_gib * 2**30)),
        budget_bytes=(None if ours.budget_gib is None
                      else int(ours.budget_gib * 2**30)),
        mlx_cache_bytes=ours.mlx_cache_bytes)
    _GOV = MemoryGovernor(**_CFG["memory"])
    _CFG["trust"] = ours.trust_remote_code
    _CFG["draft_head"], _CFG["draft_k"] = ours.draft_head, ours.draft_k
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        ram = 0
    mx.set_cache_limit(_GOV.mlx_cache_bytes)
    attention.install()
    kv_dir = os.path.expanduser(ours.kv_cache_dir)
    os.makedirs(kv_dir, exist_ok=True)
    kv_bytes = (_kv_budget(kv_dir) if ours.kv_cache_gib is None
                else int(ours.kv_cache_gib * 2**30))

    def paged(*_args, **_kwargs):
        _STATE["paged"] = PagedPromptCache(kv_dir, kv_bytes)
        return _STATE["paged"]

    srv.LRUPromptCache = paged
    where = f"prompt caches on SSD at {kv_dir} (<= {kv_bytes / 2**30:.1f} GiB)"
    lim = _GOV.memory_bytes
    print(f"[streamlx] ram guard: {ram / 2**30:.0f} GiB RAM, "
          + (f"MLX memory <= {lim / 2**30:.1f} GiB, " if lim else "")
          + f"{where}, mlx buffer-cache cap {_GOV.mlx_cache_bytes / 2**30:.1f} GiB"
          + (" (auto)" if _GOV.auto_cache and lim else ""),
          file=sys.stderr)
    for pair in ours.tokenizer_config:
        key, sep, val = pair.partition("=")
        if not sep:
            ap.error(f"--tokenizer-config expects KEY=JSON, got {pair!r}")
        try:
            _CFG["tokenizer_config"][key] = json.loads(val)
        except json.JSONDecodeError:
            _CFG["tokenizer_config"][key] = val  # bare strings are fine

    if not any(a.startswith("--prefill-step-size") for a in rest):
        # Each chunk's expert sweep reads ~every expert once, so prefill
        # bytes scale ~1/chunk. 4096 halves 2048's reads (Qwen3.6, 2.5K
        # prompt: 10.3 -> 7.4 s) for +1.4 GiB peak on an 8K prompt; 8192
        # costs 3 GiB more there and gains little more.
        rest += ["--prefill-step-size", str(PREFILL_STEP)]
    srv.ModelProvider = StreamingModelProvider
    srv._run_http_server = _run_http_server
    sys.argv = [sys.argv[0]] + rest
    srv.main()


if __name__ == "__main__":
    main()
