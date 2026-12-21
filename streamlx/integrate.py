"""Model integration: replace each layer's `switch_mlp` with a streaming
wrapper that computes the MoE FFN from the ExpertPool (pread-backed) instead
of the resident stacked tensors.

The wrapper is signature-compatible with SwitchGLU.__call__(x, indices):
the surrounding SparseMoeBlock (gate, top-k, score weighting, shared expert)
is untouched, so the only change in the graph is where expert weights live.

Sync point (by design): routed indices must be materialized per layer per
step to drive fetch decisions — this is the fundamental gate-then-fetch
dependency of expert streaming.
"""

from __future__ import annotations

import importlib.util
import itertools
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from mlx import nn

from .pool import (
    KEEPALIVE,
    StreamingSwitchMLP,
    gpu_hold,
    keepalive_wait,
    switch_forward,
)
from .reader import ExpertReader
from .stindex import SafetensorsIndex

_PF_EX = None   # the prefill sweeps' read queue: two batches in flight


def _pf_ex():
    global _PF_EX
    if _PF_EX is None:
        _PF_EX = ThreadPoolExecutor(max_workers=2,
                                    thread_name_prefix="streamlx-pf")
    return _PF_EX


# Prefill reads run ahead of the compute through one queue: a sweep's own
# batches, then the next streamed layer's first reads, at most _NEXT_BYTES of
# experts queued and not yet used. The next layer sees the same tokens, so it
# routes most of its experts too, and the drive would otherwise idle through
# this layer's tail and the next layer's attention. The next layer's are only
# read by a sweep that routes at least _NEXT_MIN_COVERAGE of its layer's
# experts: below it (a short chunk after a prompt-cache hit), too many of
# those reads would go unused.
_NEXT_MIN_COVERAGE = 0.7
_NEXT_BYTES = 512 * 2**20
# Per-batch caps for _expert_sweep and next-layer read-ahead: at most
# _SWEEP_BATCH_MAX experts and _SWEEP_BATCH_BYTES per mini-slab so fresh
# reader-thread NumPy slabs and in-flight GPU slabs stay bounded on large
# experts (e.g. DeepSeek-V4.1, Inkling-2-Small, Mistral-Large-4).
_SWEEP_BATCH_MAX = 16
_SWEEP_BATCH_BYTES = 64 * 2**20

# The cache of the prefill chunk in flight (prefill_cache), and the last layer
# whose entry its streamed layers have evaluated.
_PREFILL = {"cache": None, "done": -1}


@contextmanager
def prefill_cache(cache):
    """Run a prefill chunk's forward in this: each streamed layer's MoE call
    then evaluates the cache entries of the layers up to it, so what they
    store is computed as the chunk passes. Left lazy until the host evaluates
    the cache after the forward, a stored state keeps the arrays it is made
    from: a linear-attention layer's conv window is three rows of its whole
    conv input (Qwen3.8: ~1.3 GiB over 36 layers for 1.6K tokens, ~3 GiB for
    4K), a rotating cache's window its chunk's keys. Evaluation order only:
    the values are the same."""
    prev = _PREFILL["cache"], _PREFILL["done"]
    _PREFILL["cache"], _PREFILL["done"] = cache, -1
    try:
        yield
    finally:
        _PREFILL["cache"], _PREFILL["done"] = prev


def _submit_slab(pool: StreamingSwitchMLP, ids: list[int],
                 slab: dict | None = None):
    """Queue reading `ids` into a recycled MLX slab (zero-copy) or a lazily
    allocated worker-thread slab (zero RAM while queued or cancelled)."""
    return _pf_ex().submit(pool.read_slab, ids, slab)


def _stock_sorted(n_routes: int, n_experts: int) -> bool:
    """Whether the stock module's call runs gather_qmm's sorted matmul
    kernel: SwitchGLU sorts its routes from 64 on, and gather_qmm takes the
    sorted kernel from 16 rows and 4 rows per expert on (MLX's GatherQMM
    rule); otherwise every row is its own matrix-vector product. streamlx
    picks the same kernel so its outputs match stock's bitwise."""
    return n_routes >= 64 and n_routes // n_experts >= 4


def _pick(w, pos, flat_shape: bool = False):
    """Routing weights of the (token, pick) pairs at flat positions `pos`,
    nested [1, 1, n] like a decode call's slot ids (flat_shape: [n])."""
    if w is None:
        return None
    sel = mx.take(w.reshape(-1), mx.array(np.asarray(pos, dtype=np.uint32)))
    return sel if flat_shape else sel[None, None]


class StreamingSwitchGLU(nn.Module):
    def __init__(self, pool: StreamingSwitchMLP):
        super().__init__()
        self.pool = pool
        # A chunk that routes more experts than the pool holds is swept
        # (_expert_sweep), capped at _SWEEP_BATCH_MAX experts and
        # _SWEEP_BATCH_BYTES per mini-slab.
        self.sweep_batch = max(
            1, min(_SWEEP_BATCH_MAX,
                   _SWEEP_BATCH_BYTES // max(1, pool.expert_bytes)))
        # Next-layer reads: the next streamed layer's wrapper (linked at
        # load), what a sweep may still queue for it (expert ids), the reads
        # the previous layer started for this layer's next sweep ([(ids,
        # future), ...]), and this layer's recent sweep routing (route counts,
        # halved every sweep), which ranks what the previous layer reads.
        self._next = None
        self._todo = None
        self._early = None
        self._hist = None
        # The pool's slot table on the GPU while every expert is resident
        # (_resident_slots), and the table it was made from.
        self._slots_mx = None
        self._slots_key = None
        # Hosts probe these to pick fused resident-tensor fast paths; None
        # sends them down the standard switch_mlp(x, indices) call.
        self.gate_proj = None
        self.up_proj = None
        self.down_proj = None

    def _own_cache_states(self) -> None:
        """prefill_cache's per-layer step: evaluate the entries of the layers
        up to this one that this forward has not (a layer with no visit past
        the last one seen starts a new forward)."""
        cache, done = _PREFILL["cache"], _PREFILL["done"]
        # this call's entry: the first of the layer's visits past the last
        # one seen (a looped stack runs a layer more than once a forward)
        later = [v for v in self.pool.visits if v > done]
        if not later:
            done = -1
        upto = min(later[0] if later else self.pool.visits[0], len(cache) - 1)
        states = []
        # from the last layer seen: what it stored after its MoE call
        # (inkling2's convolution states) is new to this one
        for c in cache[max(done, 0):upto + 1]:
            try:
                st = c.state
            except Exception:  # noqa: BLE001, S112 — nothing stored yet
                continue
            todo = [st]
            while todo:
                x = todo.pop()
                if isinstance(x, mx.array):
                    states.append(x)
                elif isinstance(x, (list, tuple)):
                    todo.extend(x)
        if states:
            mx.async_eval(states)
        _PREFILL["done"] = upto

    def _resident_slots(self) -> mx.array | None:
        """With every expert of the layer resident, the slot of each expert as
        a GPU array (rebuilt when the table changes, as a resize may move
        experts); else None."""
        p = self.pool
        if not p.holds_all():
            return None
        key = p._slot_ver
        if key != self._slots_key:
            self._slots_mx, self._slots_key = mx.array(p.slot_table), key
        return self._slots_mx

    def _by_expert(self, x: mx.array, slots: mx.array, indices: mx.array,
                   w=None) -> mx.array:
        """A several-row call on the per-row kernel, its picks in slot order.
        The rows of a pass share experts (four drafted tokens' 32 picks use
        about 19), and the kernel reads a pick's weights faster when the pick
        before it read the same ones: 10 to 18% of the expert time at 4 to
        16 rows. A pick's output is its own matrix-vector product, so the
        order changes no value (mlx-lm itself sorts from 64 picks on). All
        on the GPU: the forward still never waits on the host."""
        b, t, k = slots.shape
        flat = slots.reshape(-1)
        order = mx.argsort(flat)
        inv = mx.argsort(order)

        def picks(a):                  # [1, P, 1] in slot order
            return a.reshape(-1)[order][None, :, None]

        y = switch_forward(x.reshape(b * t, -1)[order // k][None],
                           picks(flat), self.pool.pool, self.pool.qparams,
                           self.pool.act,
                           escales=(None if self.pool.escales is None
                                    else self._esc(picks(indices))),
                           weights=None if w is None else picks(w))
        return y.reshape(b * t * k, -1)[inv].reshape(b, t, k, -1)

    def _remap(self, idx: np.ndarray) -> np.ndarray:
        slots = self.pool.slot_table[idx]
        if (slots == self.pool.SENTINEL).any():
            raise RuntimeError(f"unmapped expert after ensure "
                               f"(layer {self.pool.layer})")
        return slots

    def _esc(self, eidx) -> tuple | None:
        """switch_forward's escales triple, or None (the common case). eidx:
        EXPERT-id index nested like the call site's slot indices — the scale
        vectors are expert-addressed while pool slots permute."""
        es = self.pool.escales
        if es is None:
            return None
        if not isinstance(eidx, mx.array):
            eidx = mx.array(eidx, dtype=mx.uint32)
        return (es[0], es[1], eidx)

    def _overlapped(self, x: mx.array, idx: np.ndarray,
                    wait=None, w=None, routed=None) -> mx.array | None:
        """Compute resident experts on the GPU while missing ones are read.

        Baseline order per layer is strictly serial — gate sync, then a
        blocking fetch (GPU idle), then the FFN (SSD idle). Here the hit half
        is dispatched with async_eval first, so the pread overlaps real GPU
        work. Exactness is preserved because switch_forward returns per-expert
        outputs *before* the router's weighted sum: each row depends only on x
        and its own expert, so computing two subsets and permuting back is
        bitwise identical (verified against the stock model by
        `streamlx validate`).

        Returns None when there is nothing to overlap (no misses, or no hits).
        `wait` is handed to the pool's fetch (the GPU keepalive), `routed`
        too (the token's experts: the pool evicts by rank, never one of them).
        """
        flat = idx.reshape(-1).tolist()
        seen, hit_ids, miss_ids = set(), [], []
        for e in flat:
            if e in seen:
                continue
            seen.add(e)
            (hit_ids if self.pool.resident(e) else miss_ids).append(e)
        if not miss_ids or not hit_ids:
            return None

        self.pool.touch(hit_ids)          # protect hit slots before evicting
        hits = set(hit_ids)
        hit_pos = [i for i, e in enumerate(flat) if e in hits]
        miss_pos = [i for i, e in enumerate(flat) if e not in hits]

        slots = [self.pool.id2slot[flat[i]] for i in hit_pos]
        y_hit = switch_forward(x, mx.array([[slots]], dtype=mx.uint32),
                               self.pool.pool, self.pool.qparams,
                               self.pool.act,
                               escales=self._esc(
                                   [[[flat[i] for i in hit_pos]]]),
                               weights=_pick(w, hit_pos))
        mx.async_eval(y_hit)              # GPU starts; CPU proceeds to fetch

        self.pool.ensure(miss_ids, wait=wait, routed=routed)

        slots = [self.pool.id2slot[flat[i]] for i in miss_pos]
        y_miss = switch_forward(x, mx.array([[slots]], dtype=mx.uint32),
                                self.pool.pool, self.pool.qparams,
                                self.pool.act,
                                escales=self._esc(
                                    [[[flat[i] for i in miss_pos]]]),
                                weights=_pick(w, miss_pos))

        y = mx.concatenate([y_hit, y_miss], axis=-2)
        if hit_pos[-1] > miss_pos[0]:
            order = hit_pos + miss_pos
            inv = [0] * len(order)
            for dst, src in enumerate(order):
                inv[src] = dst
            y = mx.take(y, mx.array(inv, dtype=mx.uint32), axis=-2)
        return y

    def _stream_forward(self, x: mx.array, idx: np.ndarray,
                        rows: dict, w=None) -> mx.array:
        """One pipelined stream's layer: the experts in the pool (the
        pipeline rewrites no slot a stream of its step uses) from their
        slots, the rest one by one from `rows`, the experts read as arrays
        for want of a slot; subsets permuted back as in _overlapped, so
        bitwise identical to one call over the pool."""
        pool = self.pool
        flat = idx.reshape(-1).tolist()
        lost = [e for e in dict.fromkeys(flat)
                if e not in rows and not pool.resident(e)]
        if lost:                     # a host changed the pool mid-step
            mx.synchronize()         # other streams' kernels leave its slots
            pool.ensure(lost)
        res = [i for i, e in enumerate(flat) if e not in rows]
        own = [i for i, e in enumerate(flat) if e in rows]
        outs = []
        if res:
            slots = [pool.id2slot[flat[i]] for i in res]
            outs.append(switch_forward(
                x, mx.array([[slots]], dtype=mx.uint32), pool.pool,
                pool.qparams, pool.act,
                escales=self._esc([[[flat[i] for i in res]]]),
                weights=_pick(w, res)))
        if own:
            # each of the stream's own experts straight from its rows (a
            # one-expert slab is a view): no copy into a shared slab
            zero = mx.zeros((1, 1, 1), dtype=mx.uint32)
            for i in own:
                e = flat[i]
                one = {p: {q: rows[e][p][q][None] for q in pool.parts}
                       for p in pool.projs}
                outs.append(switch_forward(x, zero, one, pool.qparams,
                                           pool.act,
                                           escales=self._esc([[[e]]]),
                                           weights=_pick(w, [i])))
        y = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=-2)
        if res and own and res[-1] > own[0]:
            order = res + own
            inv = [0] * len(order)
            for dst, src in enumerate(order):
                inv[src] = dst
            y = mx.take(y, mx.array(inv, dtype=mx.uint32), axis=-2)
        if KEEPALIVE:
            mx.async_eval(y)         # as the decode path: GPU starts now
        return y

    def _pooled(self, x: mx.array, idx: np.ndarray,
                slots: np.ndarray, w=None) -> mx.array:
        """A non-decode call over pool slots on the kernel stock's call
        uses (_stock_sorted): sorted by slot where stock sorts and takes the
        sorted kernel (a pool holds at most the layer's experts, so
        gather_qmm takes that kernel here too), else the per-row path."""
        pool = self.pool
        if not _stock_sorted(slots.size, pool.n_experts):
            return switch_forward(x, mx.array(slots), pool.pool, pool.qparams,
                                  pool.act,
                                  escales=self._esc(idx.astype(np.uint32)),
                                  weights=w)
        b, t, k = slots.shape
        flat = slots.reshape(-1)
        order = np.argsort(flat, kind="stable")
        xs = mx.take(x.reshape(b * t, -1),
                     mx.array((order // k).astype(np.uint32)), axis=0)
        eidx = idx.reshape(-1)[order].astype(np.uint32)
        y = switch_forward(xs, mx.array(flat[order]), pool.pool,
                           pool.qparams, pool.act,
                           escales=self._esc(mx.array(eidx)),
                           sorted_indices=True,
                           weights=_pick(w, order, flat_shape=True))
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        y = mx.take(y, mx.array(inv.astype(np.uint32)), axis=0)
        return y.reshape(b, t, k, -1)

    def _plan_next_layer(self, n_routed: int, n_read: int) -> None:
        """What a sweep may read ahead for the next layer (self._todo, in id
        order; see _read_next_layer): as many experts as it reads itself, the
        next layer's most-routed in recent sweeps (its lowest ids before it
        has swept) that its pool does not hold. Nothing below
        _NEXT_MIN_COVERAGE, while the next layer still holds earlier reads,
        and when its pool would hold the whole call (no sweep)."""
        nxt, self._todo = self._next, None
        if (nxt is None or nxt._early is not None
                or n_routed < _NEXT_MIN_COVERAGE * self.pool.n_experts
                or nxt.pool.n_slots >= n_routed):
            return
        p, h = nxt.pool, nxt._hist
        rank = (np.argsort(-h, kind="stable") if h is not None
                else np.arange(p.n_experts))
        self._todo = sorted([int(e) for e in rank
                             if not p.resident(int(e))][:n_read])
        nxt._early = []

    def _read_next_layer(self, ahead: int) -> None:
        """Queue the next layer's reads that fit under _NEXT_BYTES with this
        sweep's `ahead` experts still to use, sized to `nxt.sweep_batch`
        (bounded by _SWEEP_BATCH_BYTES) and allocated lazily on the reader
        threads via pool.read_slab."""
        if not self._todo:
            return
        nxt = self._next
        p, bs, early = nxt.pool, nxt.sweep_batch, nxt._early
        queued = sum(len(ids) for ids, _ in early)
        room = (max(bs, _NEXT_BYTES // p.expert_bytes) - queued
                - ahead * self.pool.expert_bytes // p.expert_bytes)
        while self._todo and min(bs, len(self._todo)) <= room:
            ids, self._todo = self._todo[:bs], self._todo[bs:]
            early.append((ids, _submit_slab(p, ids)))
            p.next_layer_reads += len(ids)
            room -= len(ids)

    def _take_early(self, routed: set) -> list:
        """The previous layer's reads for this call: (ids, fut) batches
        already under way or done that hold at least one expert in `routed`.
        Unstarted batches are cancelled (the call now knows what it routes)."""
        early, self._early = self._early, None
        if not early:
            return []
        keep = []
        for ids, fut in early:
            if fut.cancel():
                continue
            used = sum(e in routed for e in ids)
            if used:
                self.pool.next_layer_used += used
                keep.append((ids, fut))
        return keep

    def _expert_sweep(self, x: mx.array, idx: np.ndarray,
                      w=None) -> mx.array:
        """Expert-major prefill: read each routed expert once, in id order.

        Resident experts run directly from the pool in one batch while the
        first missing batch is read from SSD (no pool copy, no stack). Missing
        experts stream in contiguous mini-slabs (at most _SWEEP_BATCH_MAX
        experts and _SWEEP_BATCH_BYTES per batch) via coalesced preadv with
        merged destination views: fresh slabs (initial batches and next-layer
        read-ahead) allocate uninitialized NumPy buffers lazily on the reader
        thread (zero RAM while queued or cancelled), read into them, and copy
        once into data-only mx.arrays off the compute thread (no mx.stack);
        recycled slabs from `free_slabs` read straight into MLX storage with
        zero copies. Bitwise-exact vs the stock module: every output row
        depends only on its own x row and its own expert, and sparse batches
        are padded when stock runs the sorted gather kernel (_stock_sorted).

        Batches dispatch with async_eval so GPU compute overlaps SSD reads,
        with in-flight batches drained to bound slab memory and recycle full
        slabs while remaining full batches can reuse them. Reads run ahead of
        compute under _NEXT_BYTES: this sweep's missing batches in id order,
        then the next layer's likely misses. The chunk's most-routed missing
        experts are adopted into the pool's free slots (never overwriting
        resident slots). One eval at the end materializes the layer output and
        frees the mini-slabs before the next layer runs.
        """
        pool = self.pool
        b, t, k = idx.shape
        P = b * t
        x_rows = x.reshape(P, -1)
        srt = _stock_sorted(idx.size, pool.n_experts)
        flat = idx.reshape(-1)                     # pair -> expert id
        row_of_pair = np.repeat(np.arange(P, dtype=np.uint32), k)

        order = np.argsort(flat, kind="stable")    # pairs grouped by expert
        sorted_e = flat[order]
        uniq, starts = np.unique(sorted_e, return_index=True)
        bounds = np.append(starts, sorted_e.size)
        counts = bounds[1:] - bounds[:-1]
        uniq_list = uniq.tolist()
        e2ui = {int(e): ui for ui, e in enumerate(uniq_list)}

        if self._hist is None:
            self._hist = np.zeros(pool.n_experts, np.float32)
        self._hist *= 0.5
        self._hist[uniq] += counts

        # the chunk's most-routed experts the pool does not hold, as many as
        # it has free slots (adopt_row only writes into free slots)
        room = pool.n_slots - len(pool.id2slot)
        top = [i for i in np.argsort(counts, kind="stable")[::-1].tolist()
               if not pool.resident(int(uniq_list[i]))][:max(0, room)]
        warm_ids = {int(uniq_list[i]) for i in top}

        res_uis = [ui for ui, e in enumerate(uniq_list) if pool.resident(e)]
        pool.sweep_resident += len(res_uis)
        res_set = {int(uniq_list[ui]) for ui in res_uis}
        miss_set = set(e2ui) - res_set

        early_batches = self._take_early(miss_set)
        early_ids = {e for ids, _ in early_batches
                     for e in ids if e in miss_set}
        self._plan_next_layer(len(uniq), len(miss_set))

        need_ids = [int(e) for e in uniq_list
                    if e in miss_set and e not in early_ids]
        own_batches = [need_ids[i0:i0 + self.sweep_batch]
                       for i0 in range(0, len(need_ids), self.sweep_batch)]
        full_batches = sum(1 for ids in own_batches
                           if len(ids) == self.sweep_batch)
        cap = max(self.sweep_batch, _NEXT_BYTES // pool.expert_bytes)
        own_cap = min(cap, 4 * self.sweep_batch)
        own, sub, ahead = {}, 0, sum(len(ids) for ids, _ in early_batches)
        free_slabs: list[dict] = []
        inflight: list[tuple] = []

        def drain(limit: int) -> None:
            """Keep at most `limit` slab batches in flight on the GPU so slabs
            recycle instead of piling up in RAM when the SSD outruns the GPU;
            stop retaining finished slabs once no remaining full batch can
            reuse them."""
            while len(inflight) > limit:
                y_done, s_done, n_rows = inflight.pop(0)
                mx.eval(y_done)
                if (n_rows == self.sweep_batch
                        and len(free_slabs) < full_batches - sub):
                    free_slabs.append(s_done)

        def queue(upto):   # this layer's missing batches, then the next one's
            nonlocal sub, ahead
            while sub < len(own_batches) and (
                    sub <= upto or ahead + len(own_batches[sub]) <= own_cap):
                ids = own_batches[sub]
                reused = (free_slabs.pop()
                          if len(ids) == self.sweep_batch and free_slabs
                          else None)
                own[sub] = _submit_slab(pool, ids, reused)
                ahead += len(ids)
                sub += 1
            if sub == len(own_batches):
                self._read_next_layer(ahead)

        def run_batch(slab, slab_rows: int, sel: np.ndarray,
                      inds: np.ndarray, eb: np.ndarray):
            viewed = pool.view_slab(slab)
            xb = mx.take(x_rows, mx.array(row_of_pair[sel]), axis=0)
            wb = _pick(w, sel, flat_shape=True)
            if srt:
                # a batch too sparse for the sorted kernel gets zero rows on
                # its last slot (outputs dropped), so it runs stock's kernel
                pad = max(16, 4 * slab_rows) - len(inds)
                if pad > 0:
                    xb = mx.concatenate(
                        [xb, mx.zeros((pad, xb.shape[-1]), xb.dtype)])
                    inds = np.append(inds, np.full(pad, inds[-1], np.uint32))
                    eb = np.append(eb, np.full(pad, eb[-1], np.uint32))
                    if wb is not None:
                        wb = mx.concatenate([wb, mx.zeros((pad,), wb.dtype)])
                y = switch_forward(xb, mx.array(inds), viewed, pool.qparams,
                                   pool.act, escales=self._esc(mx.array(eb)),
                                   sorted_indices=True, weights=wb)  # [Nb, D]
                if pad > 0:
                    y = y[:-pad]
            else:
                y = switch_forward(xb[None], mx.array(inds)[None, :, None],
                                   viewed, pool.qparams, pool.act,
                                   escales=self._esc(
                                       mx.array(eb)[None, :, None]),
                                   weights=None if wb is None
                                   else wb[None, :, None])[0, :, 0]
            mx.async_eval(y)       # GPU busy while the next batch is read
            return y

        # Start SSD reads before resident compute so batch 0 overlaps GPU work
        queue(0)
        outs, sel_parts = [], []
        if res_uis:
            res_uis.sort(key=lambda ui: pool.id2slot[int(uniq_list[ui])])
            res_sel = np.concatenate([order[bounds[ui]:bounds[ui + 1]]
                                      for ui in res_uis])
            res_slots = np.repeat(
                np.array([pool.id2slot[int(uniq_list[ui])] for ui in res_uis],
                         dtype=np.uint32),
                counts[res_uis])
            res_eb = np.repeat(uniq[res_uis].astype(np.uint32),
                               counts[res_uis])
            if (srt and max(16, 4 * pool.n_slots) - len(res_slots)
                    > max(64, len(res_slots))):
                # very sparse resident occupancy under sorted kernel: gather
                # only those few slots so padding stays small
                sl = mx.array(
                    [pool.id2slot[int(uniq_list[ui])] for ui in res_uis],
                    dtype=mx.uint32)
                res_slab = {p: {q: mx.take(pool.pool[p][q], sl, axis=0)
                                for q in pool.parts} for p in pool.projs}
                res_inds = np.repeat(
                    np.arange(len(res_uis), dtype=np.uint32), counts[res_uis])
                outs.append(run_batch(res_slab, len(res_uis), res_sel,
                                      res_inds, res_eb))
                del res_slab
            else:
                outs.append(run_batch(pool.pool, pool.n_slots, res_sel,
                                      res_slots, res_eb))
            sel_parts.append(res_sel)

        def consume_slab(ids: list[int], slab: dict) -> None:
            rows_used = [(ri, e, e2ui[e]) for ri, e in enumerate(ids)
                         if e in miss_set]
            if not rows_used:
                if (len(ids) == self.sweep_batch
                        and len(free_slabs) < full_batches - sub):
                    free_slabs.append(slab)
                return
            pool.sweep_experts += len(rows_used)
            uis = [ui for _, _, ui in rows_used]
            sel = np.concatenate([order[bounds[ui]:bounds[ui + 1]]
                                  for ui in uis])
            inds = np.repeat(
                np.array([ri for ri, _, _ in rows_used], dtype=np.uint32),
                counts[uis])
            eb = np.repeat(
                np.array([e for _, e, _ in rows_used], dtype=np.uint32),
                counts[uis])
            y_b = run_batch(slab, len(ids), sel, inds, eb)
            outs.append(y_b)
            sel_parts.append(sel)
            if warm_ids:
                for ri, e, _ in rows_used:
                    if e in warm_ids:      # into a free slot
                        pool.adopt_row(e, slab, ri)
            inflight.append((y_b, slab, len(ids)))

        while early_batches:
            ids, fut = early_batches.pop(0)
            t0 = time.perf_counter()
            slab = fut.result()
            del fut
            pool.sweep_fetch_s += time.perf_counter() - t0
            ahead -= len(ids)
            queue(0)
            consume_slab(ids, slab)
            del slab
            drain(1 if sub == len(own_batches) else 2)

        for bi, ids in enumerate(own_batches):
            t0 = time.perf_counter()
            slab = own.pop(bi).result()
            pool.sweep_fetch_s += time.perf_counter() - t0
            ahead -= len(ids)
            queue(bi + 1)
            consume_slab(ids, slab)
            del slab
            drain(1 if sub == len(own_batches) else 2)

        drain(0)
        free_slabs.clear()

        if warm_ids:
            for i in np.argsort(counts, kind="stable"):  # ascending count
                e = int(uniq_list[i])
                if e in warm_ids and e in pool.id2slot:
                    pool.id2slot.move_to_end(e)          # most-frequent = MRU
        y = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        all_sel = (sel_parts[0] if len(sel_parts) == 1
                   else np.concatenate(sel_parts))
        inv = np.empty(all_sel.size, dtype=np.uint32)
        inv[all_sel] = np.arange(all_sel.size, dtype=np.uint32)
        y = mx.take(y, mx.array(inv), axis=0)
        y = y.reshape(b, t, k, -1)
        # One eval materializes the layer output, freeing this layer's
        # mini-slabs before the next layer runs.
        mx.eval(y)
        return y

    def __call__(self, x: mx.array, indices: mx.array,
                 scores: mx.array | None = None, **_kw) -> mx.array:
        if x.ndim == 2:
            # hosts that flatten [B, T, D] -> [P, D] before the switch call
            return self.__call__(x[None], indices[None],
                                 None if scores is None else scores[None],
                                 **_kw).squeeze(0)
        # `scores` / extra kwargs are fusion hints some hosts pass; returning
        # per-expert outputs (ndim == scores.ndim + 1) makes the caller
        # apply the weighted sum itself. An activation that takes the
        # routing weights (deepseek_v41) gets them, pair by pair (w).
        w = scores if self.pool.act_weights else None
        decode = indices.shape[0] * indices.shape[1] == 1  # shape is metadata
        hint, self.pool.call_hint = self.pool.call_hint, None
        during, self.pool.during_reads = self.pool.during_reads, None
        if hint is not None and decode:
            idx = (np.array(indices) if hint.idx is None
                   else hint.idx.reshape(indices.shape))
            return self._stream_forward(x, idx, hint.rows, w)
        # (a pipelined stream's token was counted where it routed)
        self.pool.since_rank += indices.shape[0] * indices.shape[1]
        # Every expert of the layer resident (a model that fits: fill() read
        # it whole) and a call on the per-row kernel (decode, a verify, a
        # short chunk): the expert ids map to slots on the GPU, with no host
        # sync, so the token's graph builds ahead of the GPU as the stock
        # module's does. The same slots and kernel as the path below, which
        # leaves the GPU idle while the host maps each layer's routing.
        # Routes count as hits; the LRU order stays as it was.
        if (hint is None and self._early is None
                and not _stock_sorted(indices.size, self.pool.n_experts)):
            slots = self._resident_slots()
            if slots is not None:
                if not decode and _PREFILL["cache"] is not None:
                    self._own_cache_states()
                self.pool.hits += indices.size
                if not decode:
                    return self._by_expert(x, slots[indices], indices, w)
                return switch_forward(x, slots[indices], self.pool.pool,
                                      self.pool.qparams, self.pool.act,
                                      escales=self._esc(indices), weights=w)
        t0 = time.perf_counter()
        # where the pool ranks, the router's logits (of the input the router
        # was given, which x is not where the experts take a projection of
        # it) ride the routing sync: the pool ranks its experts by them
        lg = self.pool.router_logits() if decode else None
        if lg is not None:
            mx.eval(indices, lg)
        idx = np.array(indices)  # materializes the gate's selection (sync)
        if decode:
            gpu_hold(time.perf_counter() - t0)   # see pool._GpuHold
            if during:
                # what the block handed over (pool.during_reads) computes
                # while this call reads, instead of after it
                mx.async_eval(*during)
        elif _PREFILL["cache"] is not None:
            self._own_cache_states()
        uniq = list(dict.fromkeys(idx.reshape(-1).tolist()))
        if len(uniq) > self.pool.n_slots:
            return self._expert_sweep(x, idx, w)
        if self._early is not None:
            self._take_early(set())   # the previous layer read for a sweep
        if not decode:
            self.pool.ensure(uniq)
            return self._pooled(x, idx, self._remap(idx), w)
        routed = None
        if lg is not None:
            self.pool.rank(np.array(lg).reshape(-1), uniq)
            routed = uniq
        # Decode reads wait with the GPU kept busy (see pool._GpuKeepalive).
        ka = keepalive_wait if KEEPALIVE else None
        f0 = self.pool.fetch_s
        y = self._overlapped(x, idx, wait=ka, w=w, routed=routed)
        if y is None:
            self.pool.ensure(uniq, wait=ka, routed=routed)
            y = switch_forward(x, mx.array(self._remap(idx)), self.pool.pool,
                               self.pool.qparams, self.pool.act,
                               escales=self._esc(idx.astype(np.uint32)),
                               weights=w)
        self.pool.note_reads(self.pool.fetch_s - f0)
        if ka is not None:
            # Dispatch the layer's experts now, so the GPU starts on them
            # while the host builds the rest of the layer.
            mx.async_eval(y)
        return y


def _switch_name(mlp) -> str | None:
    """A MoE block's stacked experts: `switch_mlp`, or inkling2's `experts`
    (gate and up in one projection)."""
    if hasattr(mlp, "switch_mlp"):
        return "switch_mlp"
    sw = getattr(mlp, "experts", None)
    if hasattr(sw, "gate_up_proj") or isinstance(sw, StreamingSwitchGLU):
        return "experts"
    return None


def _moe_block(layer):
    """The submodule holding the stacked experts: `mlp` in most mlx-lm MoE
    models, `ffn` in deepseek_v4."""
    for attr in ("mlp", "ffn"):
        m = getattr(layer, attr, None)
        if m is not None and _switch_name(m) is not None:
            return m
    return None


def _uncompile_ffn(layer) -> None:
    """Hosts that mx.compile a layer's FFN half for single-token decode must
    run it eagerly once the switch is pool-backed: the wrapper materializes
    the routing indices (a sync) to know which experts to read, and an eval
    inside a compiled function is an error."""
    if getattr(layer, "compile_ffn", None):
        layer.compile_ffn = False
    if getattr(layer, "_ffn_c", None) is not None:
        layer._ffn_c = None


def _n_args(fn) -> int:
    import inspect

    try:
        return len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return 0


_TAPPED: dict = {}    # a router's class -> its subclass that reports inputs


def _tap_router(mlp, sw, pool) -> None:
    """Find a MoE block's router, give the pool its logits (pool.router,
    x -> logits) and have it report each input to the pool (pool.saw): the
    pool ranks by the logits of what the router itself was given, whoever
    calls it (the block's code, the fused visit, a pipeline adapter) and
    whatever the experts are given (kimi_k3's latent experts take a
    projection of it). Every block keeps, beside its stacked experts, a
    router that is one matrix [experts, hidden]: a Linear `gate` (qwen3,
    mistral_large4), or a gate module holding `weight` (deepseek's MoEGate,
    inkling2's TopKRouter). It is found by that shape, not by name; what the
    model does after the matrix (softmax, sigmoid, a bias, groups) is not
    needed, the pool only ranks. None is found unless exactly one module of
    the block qualifies. The router's class becomes a subclass of its own
    that adds only the report: its parameters, their names and isinstance
    stay. It holds its pool weakly: the pool's logits hold the router, and
    a cycle would keep a dropped model's pools (their slots) until the
    garbage collector found it."""
    skip = {id(m) for _, m in sw.named_modules()}
    found = []
    for _, m in mlp.named_modules():
        if m is mlp or id(m) in skip:
            continue
        try:
            w = m.weight
        except (AttributeError, KeyError):
            continue
        if isinstance(w, mx.array) and w.ndim == 2 \
                and w.shape[0] == pool.n_experts:
            found.append(m)
    if len(found) != 1:
        return
    gate = found[0]
    cls = getattr(type(gate), "_streamlx_base", type(gate))
    if "Linear" in cls.__name__:
        pool.router = lambda x: cls.__call__(gate, x)    # (not reported)
        pool._tap_y = True
    elif gate.weight.dtype in (mx.float32, mx.float16, mx.bfloat16):
        # Cache gate.weight.T in native dtype (invalidated if weight changes),
        # avoiding a per-token FP32 cast and transpose of [E, D].
        cached = [None, None]

        def _gate_logits(x, _g=gate, _c=cached):
            w = _g.weight
            if _c[0] is not w:
                _c[0], _c[1] = w, w.T
            return x.astype(w.dtype) @ _c[1]

        pool.router = _gate_logits
    else:
        return
    gate._streamlx_pool = weakref.ref(pool)
    if type(gate) is cls:
        sub = _TAPPED.get(cls)
        if sub is None:
            def __call__(self, x, *args, **kwargs):
                y = cls.__call__(self, x, *args, **kwargs)
                to = self._streamlx_pool()
                if to is not None:
                    to.saw(x, y)
                return y

            sub = _TAPPED[cls] = type(cls.__name__, (cls,), {
                "__call__": __call__, "_streamlx_base": cls,
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__})
        gate.__class__ = sub


def _wrap(layer, mlp, pool) -> None:
    """Swap a block's stacked experts for the streaming wrapper, carrying
    over what the stock module computed besides the gathers."""
    name = _switch_name(mlp)
    sw = getattr(mlp, name)
    _tap_router(mlp, sw, pool)
    # A non-default activation (deepseek_v4's LimitedSwiGLU, inkling2's
    # act_fn) must survive the swap; plain SwiGLU stays on the fused default.
    act = getattr(sw, "activation", None)
    if act is None:
        act = getattr(sw, "act_fn", None)
    if type(act).__name__ != "SwiGLU":
        pool.act = act
        # deepseek_v41 weights each expert's activation before its down
        # projection: act(up, gate, weights)
        pool.act_weights = act is not None and _n_args(act) >= 3
    # nvfp4 tensor scales the loader computed (Inkling 2's source
    # checkpoints): the reader copies the stock values into the slots
    for proj, parts in pool.triples_loc.items():
        loc = parts.get("global_scale")
        if loc is not None and loc.derived:
            gs = getattr(sw, proj).global_scale
            mx.eval(gs)
            pool.reader._vectors[loc.name] = np.array(gs, dtype=np.float32)
    # Per-expert output scales are tiny [E] vectors riding the module being
    # dropped: materialize them now (expert tensors stay lazy). Trivial
    # all-ones stays None so models without them pay nothing.
    gsv = getattr(sw, "gate_scale", None)
    osv = getattr(sw, "out_scale", None)
    if gsv is not None and osv is not None:
        mx.eval(gsv, osv)
        if not (mx.all(gsv == 1) & mx.all(osv == 1)).item():
            pool.escales = (gsv, osv)
    _uncompile_ffn(layer)
    setattr(mlp, name, StreamingSwitchGLU(pool))


def _wrap_moe_layers(model, model_dir: str, slots_for, *,
                     index: SafetensorsIndex, reader: ExpertReader,
                     min_slots: int | None = None,
                     require: bool = True) -> dict[int, StreamingSwitchMLP]:
    """Wrap every MoE layer in `model` with a StreamingSwitchMLP, link
    next-layer prefill read-ahead, and record looped layer visits."""
    pools: dict[int, StreamingSwitchMLP] = {}
    for i, layer in enumerate(model.layers):
        mlp = _moe_block(layer)
        if mlp is None:
            continue
        pool = StreamingSwitchMLP(model_dir, i, slots_for(i), index=index,
                                  reader=reader)
        _wrap(layer, mlp, pool)
        if min_slots is not None:
            pool.min_slots = min(min_slots, pool.n_experts)
        pools[i] = pool
    if require and not pools:
        raise RuntimeError("no MoE layers found to wrap")
    _link_next_layers(model, pools)
    _set_visits(model, pools)
    return pools


def install_streaming(model, model_dir: str, n_slots: int):
    """Swap every MoE layer's switch_mlp for a streaming wrapper.

    Returns (pools, reader) — reader is shared (one fd set, global IO stats).
    """
    index = SafetensorsIndex(model_dir)
    reader = ExpertReader(index)
    pools = _wrap_moe_layers(model, model_dir, lambda _i: n_slots,
                             index=index, reader=reader)
    _fuse_visits(model)
    return pools, reader


def _fuse_visits(model) -> None:
    """Inkling 2: its layer visit in about half the kernels, the same values
    (inkling2_step: applied only where it reproduces mlx-lm's bit for bit)."""
    if getattr(model, "model_type", None) in ("inkling2", "inkling2_loop"):
        from .inkling2_step import fuse

        fuse(model)


def _link_next_layers(model, pools: dict) -> None:
    """Point each streamed layer at the streamed one that runs after it, for
    prefill next-layer reads (dense layers between them see the same tokens
    too). In the order the layers run: a looped stack (Inkling 2 Mini) goes
    from its loop's last layer back to the loop's first on some passes and
    on to the next layer on the last, so that layer gets no link (reads
    queued for the layer after the loop would be held through every pass)."""
    lm = getattr(getattr(model, "model", None), "language_model", None)
    visits = getattr(lm, "layer_visits", None) or model.layers
    at = {id(layer): i for i, layer in enumerate(model.layers)}
    order = [at[id(layer)] for layer in visits if at.get(id(layer)) in pools]
    after: dict = {}
    for a, b in itertools.pairwise(order):
        after.setdefault(a, set()).add(b)

    def switch(i):
        m = _moe_block(model.layers[i])
        return getattr(m, _switch_name(m))

    for a, bs in after.items():
        if len(bs) == 1:
            switch(a)._next = switch(next(iter(bs)))


def _set_visits(model, pools: dict) -> None:
    """A looped stack (Inkling 2 Mini runs layers 6-17 three times a token)
    keeps a cache entry a layer visit: each pool learns its layer's."""
    lm = getattr(getattr(model, "model", None), "language_model", None)
    visits = getattr(lm, "layer_visits", None)
    if visits is None or len(visits) == len(model.layers):
        return
    at = {id(layer): i for i, layer in enumerate(model.layers)}
    for p in pools.values():
        p.visits = []
    for j, layer in enumerate(visits):
        p = pools.get(at[id(layer)])
        if p is not None:
            p.visits.append(j)


def _vlm_export_shim(model_dir: str) -> dict | None:
    """mlx-vlm exports of text-only models prefix every tensor AND every
    per-path quantization override with "language_model.", which stock
    mlx-lm text impls don't expect (strict load fails on the extra keys,
    and the override table would silently never match a module). Detected
    via the safetensors index; returns a model_config overlay whose
    quantization table has both spellings, and installs a sanitize wrapper
    that strips the prefix from the weights unless the mlx-lm class wraps a
    language_model itself (the qwen3_5 family), which takes them as they
    are. None/no-op for native exports."""
    from .stindex import read_config, read_weight_map

    try:
        wm = read_weight_map(model_dir)
    except FileNotFoundError:     # a single-file checkpoint
        return None
    if not wm or not all(k.startswith("language_model.") for k in wm):
        return None

    import mlx_lm.utils as _u

    def _remap(k: str) -> str:
        # mlx-vlm wraps the router matrix in a proj Linear; mlx-lm's
        # MoEGate holds it directly as `gate.weight`.
        return k.removeprefix("language_model.").replace(
            ".mlp.gate.proj.", ".mlp.gate.")

    cfg = read_config(model_dir)
    model_cls, _ = _u._get_classes(config=cfg)
    if not getattr(model_cls, "_streamlx_vlm_sanitize", False):
        prev = getattr(model_cls, "sanitize", None)

        def sanitize(self, weights):
            if prev is not None:
                weights = prev(self, weights)
            if "language_model" not in self and any(
                    k.startswith("language_model.") for k in weights):
                weights = {_remap(k): v for k, v in weights.items()}
            return weights

        model_cls.sanitize = sanitize
        model_cls._streamlx_vlm_sanitize = True

    quant = cfg.get("quantization")
    if not quant:
        return None
    return {"quantization": {**quant,
                             **{_remap(k): v for k, v in quant.items()}}}


def _routed_topk(model_dir: str, default: int = 8) -> int:
    """The checkpoint's num_experts_per_tok (top level or text_config)."""
    from .stindex import read_config

    try:
        cfg = read_config(model_dir)
    except (OSError, ValueError):
        return default
    for c in (cfg, cfg.get("text_config") or {}):
        v = c.get("num_experts_per_tok")
        if isinstance(v, int) and v > 0:
            return v
    return default


def _vlm_hint(model: str, version: str) -> str:
    """What to run when `model`'s code in mlx-vlm is missing: an upgrade to
    the release that has it (a plain `pip install` leaves an older mlx-vlm
    as it is)."""
    return (f"{model} needs mlx-vlm {version} or later: "
            f"pip install -U 'mlx-vlm>={version}'")


def _checkpoint_loader(model_dir: str):
    """The loader for a checkpoint mlx-lm can't run: DeepSeek-V4.1 with Engram
    layers (mlx-lm refuses them), Qwen3.8 and Qwen4 (not in mlx-lm): mlx-vlm
    has them. Mistral 5: streamlx's own port (mistral5). Also for an oQ export
    of Inkling 2, which mlx-lm runs under its own layout. Raises ImportError, naming what to install, when the model's
    code is not installed."""
    from .stindex import read_config

    try:
        cfg = read_config(model_dir)
    except (OSError, ValueError):
        return None
    if (cfg.get("model_type") == "deepseek_v41"
            and (cfg.get("text_config") or cfg).get("engram_layer_ids")):
        try:
            from .deepseek_v41 import load_v41
        except ImportError as e:
            raise ImportError(_vlm_hint("DeepSeek-V4.1 with Engram layers",
                                        "0.7.12")) from e
        return load_v41
    if cfg.get("model_type") in ("qwen4_exp", "qwen4_moe"):
        qwen4 = cfg["model_type"] == "qwen4_moe"
        hint = (_vlm_hint("Qwen4", "0.8.3") if qwen4
                else _vlm_hint("Qwen3.8", "0.7.12"))
        try:
            from .qwen4_exp import load_qwen4_exp
        except ImportError as e:
            raise ImportError(hint) from e
        if (qwen4 and importlib.util.find_spec("mlx_vlm.models.qwen4_moe")
                is None):
            raise ImportError(hint)
        return load_qwen4_exp
    if cfg.get("model_type") == "mistral_large5":
        from .mistral5 import load_mistral5

        return load_mistral5
    if cfg.get("model_type") in ("inkling2", "inkling2_loop"):
        try:
            import mlx_lm.models.inkling2  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "Inkling 2 needs mlx-lm with its inkling2 model, still an open "
                "pull request: pip install "
                "git+https://github.com/ml-explore/mlx-lm@refs/pull/2061/head"
            ) from e
        if cfg["model_type"] == "inkling2_loop" and not _has_loop():
            raise ImportError(
                "Inkling 2 Mini needs mlx-lm with the looped inkling2 model, "
                "still an open pull request: pip install "
                "git+https://github.com/ml-explore/mlx-lm@refs/pull/2086/head")
        from .inkling2 import is_oq_export, load_inkling2

        if is_oq_export(cfg):
            return load_inkling2
    return None


def _has_loop() -> bool:
    """Whether the installed mlx-lm's inkling2 has the looped stack (Inkling 2
    Mini's: its text config takes a loop_config)."""
    try:    # mlx-lm's layout from #2082: the model is a package
        from mlx_lm.models.inkling2.config import TextArgs
    except ImportError:
        import mlx_lm.models.inkling2 as stock

        TextArgs = getattr(stock, "TextArgs", None)
    return "loop_config" in getattr(TextArgs, "__dataclass_fields__", {})


def _close_all(*objs) -> None:
    """Call idempotent .close() on each object, ignoring missing methods."""
    for obj in objs:
        fn = getattr(obj, "close", None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001 — never mask an earlier load error
                pass


def load_streaming_model(model_dir: str, budget_bytes: int,
                         k: int | None = None,
                         trust_remote_code: bool = False,
                         tokenizer_config: dict | None = None,
                         model_config: dict | None = None,
                         loader=None):
    """Load with lazy=True, wrap MoE layers, materialize ONLY the trunk.

    The replaced SwitchGLU modules are dropped before any eval, so expert
    tensors are never materialized: resident memory = trunk + pools. Budget
    is split per layer by that layer's actual expert byte size (equal
    bytes a layer). Every streamed layer keeps at
    least k slots (default: the model's experts per token, which one decode
    step needs at once; 8 if the config does not say).

    loader: optional host load hook for checkpoints mlx-lm's registry can't
    build (VLM-packaged model types, vendored implementations). Called as
    loader(model_dir, tokenizer_config=..., model_config=...) and must
    return (model, tokenizer) with LAZY weights, `model.layers` exposing
    the decoder stack, and MoE blocks discoverable by _moe_block. The
    mlx-lm path (and its vlm-export shim) is skipped.
    """
    if k is None:
        k = _routed_topk(model_dir)
    tok_cfg = dict(tokenizer_config or {})
    if trust_remote_code:
        tok_cfg["trust_remote_code"] = True
    if loader is None:
        loader = _checkpoint_loader(model_dir)
    if loader is not None:
        model, tokenizer = loader(model_dir, tokenizer_config=tok_cfg or None,
                                  model_config=model_config)
    else:
        from mlx_lm import load as _load

        cfg_overlay = _vlm_export_shim(model_dir) or {}
        cfg_overlay.update(model_config or {})
        model, tokenizer = _load(model_dir, lazy=True,
                                 tokenizer_config=tok_cfg,
                                 model_config=cfg_overlay or None)
    reader = None
    try:
        index = SafetensorsIndex(model_dir)
        reader = ExpertReader(index)
        moe_layers = [i for i, l in enumerate(model.layers)
                      if _moe_block(l) is not None]
        bpe = {i: index.layer_expert_bytes(i) for i in moe_layers}
        n_exp = {i: next(iter(index.switch_triples(i).values()))["weight"]
                 .shape[0] for i in moe_layers}
        first = split_slots(budget_bytes,
                            {i: (bpe[i], n_exp[i], min(k, n_exp[i]))
                             for i in moe_layers})
        pools = _wrap_moe_layers(model, model_dir, lambda i: max(k, first[i]),
                                 index=index, reader=reader, min_slots=k,
                                 require=False)
        # the trunk: the experts' modules were replaced before any eval and
        # never materialize
        mx.eval(model.parameters())
        # Pool slot buffers are plain-object attrs, invisible to parameters();
        # eval them on the loader thread so multi-threaded hosts never touch
        # lazy arrays stream-bound to a thread they don't run on.
        mx.eval([t for p in pools.values()
                 for proj in p.pool.values() for t in proj.values()])
        _fuse_visits(model)
    except BaseException:
        # close what the load opened (the reader's files and threads, a
        # model's own readers such as Qwen3.8's PLE rows): a host that
        # retries a failed load would open them again
        _close_all(model, reader)
        raise
    return model, tokenizer, pools, reader


def pool_bytes(pools: dict) -> int:
    """The bytes the pools' slots hold."""
    return sum(p.n_slots * p.expert_bytes for p in pools.values())


def pool_floor(pools: dict) -> int:
    """The bytes the pools hold at their smallest (each pool's min_slots)."""
    return sum(p.min_slots * p.expert_bytes for p in pools.values())


PREFILL_MIN = 256   # a prompt chunk from this many tokens gets room of its own
PREFILL_TOKEN_BYTES = 4 * 2**20   # its working memory a token until measured
#                                   (DeepSeek-V4.1's 4 MiB, the most of the models run)


def prefill_chunks(n: int, step: int, most: int = 0) -> list[int]:
    """Prefill chunk sizes for n tokens: as many as step-size chunks take,
    one fewer when the last would be under a quarter step, more when a chunk
    would pass `most` tokens, evened out. Each chunk's expert sweep reads
    ~every expert, so a small last chunk costs as many bytes as a full one."""
    k = -(-n // step)
    if k > 1 and n - (k - 1) * step < step // 4:
        k -= 1
    if most:
        k = max(k, -(-n // most))
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def prefill_plan(n: int, budget: float, floor: float,
                 step: int) -> tuple[list[int], float]:
    """A prompt of n tokens prefilled inside a pool budget: its chunks
    (prefill_chunks: none needing more working memory, PREFILL_TOKEN_BYTES a
    token, than the budget leaves beside pools of `floor` bytes) and the
    pool bytes that leave room for the largest. The pools sit idle while a
    chunk's experts pass through the sweep's buffer, so they shrink for
    prefill and grow back for decoding."""
    most = max(PREFILL_MIN, int((budget - floor) / PREFILL_TOKEN_BYTES))
    sizes = prefill_chunks(n, step, most)
    if sizes[0] < PREFILL_MIN:
        return sizes, budget
    return sizes, max(floor, budget - sizes[0] * PREFILL_TOKEN_BYTES)


def memory_limit() -> int:
    """A default limit for MLX's memory: 95% of the GPU working set the system
    recommends. Past that set a computation can come out wrong, not only
    slow, so hosts keep under it."""
    return int(0.95 * mx.device_info()["max_recommended_working_set_size"])


def budget_within(limit: int, pools: dict, reserve: int = 0) -> int:
    """The expert budget a memory limit leaves once the model is loaded: the
    limit less what is resident beside the pools and `reserve` (what decoding
    and a prompt cache will add); at least 1 GiB."""
    resident = mx.get_active_memory() - pool_bytes(pools)
    return max(int(limit - resident - reserve), 2**30)


def split_slots(budget_bytes: float, layers: dict) -> dict:
    """Slots a pool for `budget_bytes` over pools given as {i: (bytes an
    expert, experts, least slots)}: equal bytes a pool, and what a pool's
    share has past all its experts goes to the others (a model whose layers'
    experts differ in size, Inkling 2's nvfp4 and mxfp8 ones, then holds every
    expert once the budget does)."""
    want, left, b = {}, dict(layers), float(budget_bytes)
    while left:
        share = b / len(left)
        full = [i for i, (eb, n, _) in left.items() if n * eb <= share]
        if not full:
            break
        for i in full:
            eb, n, _ = left.pop(i)
            want[i] = n
            b -= n * eb
    for i, (eb, n, least) in left.items():
        want[i] = max(least, min(n, int(b / len(left) / eb)))
    return want


def resize_pools(pools: dict, budget_bytes: float, fill: bool = True) -> int:
    """Split `budget_bytes` over `pools` the way load_streaming_model splits
    its budget (split_slots: equal bytes a pool, at least its min_slots, at
    most its experts) and resize each pool to its share
    (StreamingSwitchMLP.resize: exact), shrinking ones first so the copies'
    transient stays one pool array; a pool that can then hold all its layer's
    experts reads the ones it lacks (fill; not with fill=False, for a size
    that is about to change). Returns the bytes the pools then hold."""
    want = split_slots(budget_bytes, {i: (p.expert_bytes, p.n_experts,
                                          p.min_slots)
                                      for i, p in pools.items()})
    for i in sorted(pools, key=lambda i: want[i] - pools[i].n_slots):
        pools[i].resize(want[i])
    mx.clear_cache()
    # a pool that can now hold every expert of its layer reads the ones it
    # lacks (the whole model, when it fits): its decoding never waits on reads
    if fill:
        for p in pools.values():
            p.fill()
    return pool_bytes(pools)


def aggregate_stats(pools: dict) -> dict:
    tot = {"hits": 0, "misses": 0, "evictions": 0, "fetch_s": 0.0,
           "sweep_experts": 0, "sweep_fetch_s": 0.0, "adopted": 0,
           "next_layer_reads": 0, "next_layer_used": 0}
    for p in pools.values():
        s = p.stats
        for k in ("hits", "misses", "evictions", "sweep_experts", "adopted",
                  "next_layer_reads", "next_layer_used"):
            tot[k] += s.get(k, 0)
        tot["fetch_s"] += s["fetch_s"]
        tot["sweep_fetch_s"] += s.get("sweep_fetch_s", 0.0)
    acc = tot["hits"] + tot["misses"]
    tot["miss_rate"] = tot["misses"] / acc if acc else 0.0
    tot["fetch_s"] = round(tot["fetch_s"], 3)
    tot["sweep_fetch_s"] = round(tot["sweep_fetch_s"], 3)
    return tot
