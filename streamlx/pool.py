"""Per-layer ExpertPool: preallocated slot tensors, id->slot LRU, fetch-on-miss.

Exactness basis: gather_qmm over relocated expert rows with remapped indices
is bitwise-identical to the full stacked call. The forward here is a
line-for-line mirror of mlx_lm SwitchGLU's decode path (no-sort branch),
parameterized by which triples (full tensors or pool slots) it runs over.

Eviction, only between steps by construction (ensure() runs before the
step's compute graph is built), requires n_slots >= k. Which expert leaves:
in decode, plain or pipelined, the one its layer's router has ranked lowest
lately (rank(), below); wherever a pool has no ranks (prefill, a block whose
router was not found) the least recently used one.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict

import mlx.core as mx
import numpy as np
try:
    from mlx_lm.models.activations import swiglu
except ImportError:    # mlx-lm's layout from 11-19 (#2082)
    from mlx_lm.layers.common import swiglu

from .reader import ExpertReader
from .stindex import PARTS, SafetensorsIndex

# STREAMLX_KEEPALIVE=0 turns off the decode-time GPU keepalive and state job
# below and the wrapper's early output dispatch (integrate.py).
KEEPALIVE = os.environ.get("STREAMLX_KEEPALIVE", "1") != "0"
GPU_HOLD = KEEPALIVE
_KEEPALIVE_PERIOD_S = 50e-6
_KEEPALIVE_LOCAL = threading.local()

# STREAMLX_EVICT: which expert a decode miss evicts, in a plain step or a
# pipelined one. "lru": the least recently used, as prefill does. "rank":
# the one the layer's router has ranked lowest lately. "auto" (default): by
# rank in the layers whose reads take RANK_MIN_FETCH_S a token or more, by
# recency in the others (ranking costs ~0.07 ms a layer and token and saves
# ~5% of the layer's reads).
RANK_EVICT = os.environ.get("STREAMLX_EVICT", "auto")
RANK_MIN_FETCH_S = 3e-3
# An expert's worth = exp(-place / k), place = where its router logit stands
# among the layer's experts (0 = the highest), k = the experts a token routes,
# averaged over tokens with a half-life of _RANK_TOKENS x the tokens whose
# experts the pool holds (n_slots / k), within _RANK_HALF_LIFE: a larger pool
# remembers longer. (Replays of four models: a wider place scale or a longer
# memory than this reads MORE than LRU on large pools.)
_RANK_TOKENS = 1.5
_RANK_HALF_LIFE = (4.0, 32.0)
# A matrix whose top-k is the routed set less often than this, on average,
# is not what routes the layer: its ranks are dropped (the pool is LRU).
_RANK_MIN_AGREE = 0.5
_RANK_PROBE = 16      # decode calls before that verdict
_FETCH_WEIGHT = 0.125  # a decode token's weight in fetch_avg (~the last 8)


class _GpuKeepalive:
    """Keeps the GPU clocked while the decode thread waits on expert reads.

    Apple GPUs lower their clock after a couple of milliseconds idle, and the
    next layer's work runs slower until it recovers. One gather at the start
    of the wait does not hold the clock (sparse bursts measured slower than a
    plain idle gap); near-continuous tiny submissions do. At most two trivial
    kernels are in flight, touching nothing the model reads. One per thread:
    an mx array is bound to the stream of the thread that made it.
    """

    def __init__(self):
        self._x = mx.zeros((8,), dtype=mx.float32)
        self._inflight: list = []

    def wait(self, futures, first: bool = False) -> None:
        futs = list(dict.fromkeys(futures))
        if not futs:
            return
        if first:
            if any(f.done() for f in futs):
                return
            ev = threading.Event()
            on_done = lambda _f, _e=ev: _e.set()
            for f in futs:
                f.add_done_callback(on_done)
                if ev.is_set():
                    break
        else:
            pending = [f for f in futs if not f.done()]
            if not pending:
                return
            ev = threading.Event()
            lock = threading.Lock()
            rem = [len(pending)]

            def on_done(_f, _e=ev, _l=lock, _r=rem):
                with _l:
                    _r[0] -= 1
                    if _r[0] == 0:
                        _e.set()

            for f in pending:
                f.add_done_callback(on_done)
        while not ev.wait(_KEEPALIVE_PERIOD_S):
            y = self._x + 1
            mx.async_eval(y)
            self._inflight.append(y)
            if len(self._inflight) > 2:
                mx.eval(self._inflight.pop(0))


class _GpuHold:
    """Holds the GPU's performance state up through a decode that syncs on
    every layer's routing.

    Such a decode gives the GPU sub-millisecond bursts with the host in
    between, and once another thread is busy next to it (one CPU-bound
    thread in any process is enough) the system can run the same work at a
    lower performance state (on an M4: 2x, at times 3.7x the time) for
    seconds on end; on a quiet machine it does not. One sustained GPU job
    of some tens of milliseconds raises the state for about two seconds;
    short jobs and the keepalive's tiny kernels do not. So the switch reports
    how long each routing sync of a one-token call took (a round trip of
    one layer, no read in it); when their recent mean runs well above the
    level seen right after a job, one job is run, a second apart at least.
    With nothing to go by, a job says where the level is: at a thread's
    first decode, then ten seconds after the last job, and twice as long
    each time such a job changed nothing. One per thread, as the keepalive.
    Pipelined steps do not report: their state drops when they read much,
    and then the reads bound the step, not the GPU (the job cost them its
    own time); the decoder's plain steps do.
    """
    WINDOW = 16        # routing syncs to a mean
    SLOW = 1.25        # a mean this many times the level: run a job
    PERIOD = 1.0       # seconds between jobs, at least
    PROBE = 10.0       # seconds without a job before one is run anyway
    MIN_JOB = 0.03     # seconds a job should last: its matmuls double below

    def __init__(self):
        self._a = None
        self._mats = 6
        self._n, self._sum = 0, 0.0
        self._level = None             # the mean when the state is up
        self._before = None            # the mean the last job followed,
        self._probing = False          # until the next mean; it was a probe
        self._probe = self.PROBE       # seconds to the next probe
        self._last = 0.0               # (long ago: the first job comes soon)

    def note(self, dt: float) -> None:
        self._sum += dt
        self._n += 1
        if self._n < self.WINDOW:
            return
        mean, self._n, self._sum = self._sum / self._n, 0, 0.0
        if self._before is not None:   # the first mean after a job
            if self._probing:          # did the probe change anything?
                self._probe = (self.PROBE if self._before > 1.1 * mean
                               else min(2 * self._probe, 8 * self.PROBE))
            self._level, self._before = mean, None
            return
        if self._level is None or mean < self._level:
            self._level = mean         # as good as it gets now
            return
        self._level *= 1.001           # a longer context costs a little more
        idle = time.perf_counter() - self._last
        slow = mean > self.SLOW * self._level and idle >= self.PERIOD
        if not slow and idle < self._probe:
            return
        self._before, self._probing = mean, not slow
        if slow:
            self._probe = self.PROBE
        self.run()

    def run(self) -> None:
        if self._a is None:
            self._a = mx.full((2048, 2048), 1 / 2048)
        t0 = time.perf_counter()
        y = self._a
        for _ in range(self._mats):
            y = y @ self._a
        mx.eval(y)
        self._last = time.perf_counter()
        if self._last - t0 < self.MIN_JOB and self._mats < 96:
            self._mats *= 2
        with _HOLD_LOCK:
            _HOLD_TOTAL[0] += 1
            _HOLD_TOTAL[1] += self._last - t0


# Jobs run and their seconds over every decode thread. A hold itself (and
# its matrix on the GPU) is its thread's alone and goes when the thread does.
_HOLD_LOCK = threading.Lock()
_HOLD_TOTAL = [0, 0.0]


def gpu_hold(dt: float) -> None:
    """A one-token decode's routing sync took dt seconds (see _GpuHold)."""
    if not GPU_HOLD:
        return
    h = getattr(_KEEPALIVE_LOCAL, "hold", None)
    if h is None:
        h = _KEEPALIVE_LOCAL.hold = _GpuHold()
    h.note(dt)


def gpu_hold_stats() -> tuple:
    """(jobs run, their seconds) over every decode thread."""
    return _HOLD_TOTAL[0], _HOLD_TOTAL[1]


def keepalive_wait(futures, first: bool = False) -> None:
    """Block until `futures` finish (first: until one of them does), keeping
    the GPU busy meanwhile."""
    ka = getattr(_KEEPALIVE_LOCAL, "ka", None)
    if ka is None:
        ka = _KEEPALIVE_LOCAL.ka = _GpuKeepalive()
    ka.wait(futures, first)


_DTYPE = {"U32": mx.uint32, "BF16": mx.bfloat16, "F16": mx.float16,
          "F32": mx.float32, "U8": mx.uint8, "U16": mx.uint16}
_HOST_DTYPE = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16,
               "F32": np.float32, "U8": np.uint8, "U16": np.uint16}


def _storage(arr) -> memoryview:
    """The array's own memory as writable bytes (MLX exports an evaluated
    array's buffer, and the GPU reads what is written there). Hold it only
    while writing: a live view keeps MLX from updating the array in place."""
    m = memoryview(arr)
    if m.readonly or not m.c_contiguous or m.nbytes != arr.nbytes:
        raise RuntimeError("array does not export its storage")
    return m.cast("B")


def switch_forward(x: mx.array, indices: mx.array, triples: dict,
                   qparams: dict, act=None, escales=None,
                   sorted_indices: bool = False, weights=None) -> mx.array:
    """Mirror of SwitchGLU.__call__ decode path (indices.size < 64, no bias).

    x: [B, T, D]; indices: [B, T, k] (expert ids for the full tensors, or
    slot ids for pool tensors). triples: {proj: {weight, scales[, biases]
    [, global_scale]}} (the float modes ship no biases; nvfp4 may carry a
    scale per expert). qparams: {proj: (in_features,
    out_features, bits, group_size, mode)}. act: the model's activation
    module when it is not plain SwiGLU, called with SwitchGLU's (up, gate)
    order. escales: optional (gate_vec[E], out_vec[E], eidx) per-expert
    output scales applied exactly as the stock module does; eidx indexes
    the vectors by EXPERT id with the same nesting as `indices` (which may
    hold pool slot ids, a different numbering). weights: routing weights
    shaped like `indices`, for an activation that applies them itself
    before the down projection (deepseek_v41), called act(up, gate, w).

    With gate and up in one projection (inkling2: gate rows even, up rows
    odd) the call mirrors that model's Experts: act(gate, up), its own.
    With no gate (Mistral 5's w1 and w2), act(up).
    """
    x = mx.expand_dims(x, -2 if sorted_indices else (-2, -3))

    def qmm(inp, proj):
        t = triples[proj]
        _, _, bits, gs, mode = qparams[proj]
        return mx.gather_qmm(inp, t["weight"], t["scales"], t.get("biases"),
                             rhs_indices=indices, transpose=True,
                             group_size=gs, bits=bits, mode=mode,
                             global_scale=t.get("global_scale"),
                             sorted_indices=sorted_indices)

    if "gate_up_proj" in triples:
        gu = qmm(x, "gate_up_proj")
        return qmm(act(gu[..., 0::2], gu[..., 1::2]), "down_proj").squeeze(-2)
    if "gate_proj" not in triples:
        # no gate (Mistral 5): up, the model's activation, down
        return qmm(act(qmm(x, "up_proj")), "down_proj").squeeze(-2)

    def esc(vec, eidx, like):
        sc = vec[eidx].astype(like.dtype)
        return sc.reshape(sc.shape + (1,) * (like.ndim - sc.ndim))

    x_up = qmm(x, "up_proj")
    x_gate = qmm(x, "gate_proj")
    if escales is not None:
        x_gate = x_gate * esc(escales[0], escales[2], x_gate)
    if act is None:
        h = swiglu(x_gate, x_up)
    elif weights is None:
        h = act(x_up, x_gate)
    else:
        h = act(x_up, x_gate, weights[..., None, None])
    x = qmm(h, "down_proj")
    if escales is not None:
        x = x * esc(escales[1], escales[2], x)
    return x.squeeze(-2)


def all_held(pools) -> bool:
    """Every pool holds every expert of its layer: a forward then never waits
    on the host (each call maps its routing to slots on the GPU) and no read
    writes a slot, so a step can be queued while the one before it runs."""
    return bool(pools) and all(p.holds_all() for p in pools.values())


class StreamingSwitchMLP:
    def __init__(self, model_dir: str, layer: int, n_slots: int,
                 index: SafetensorsIndex | None = None,
                 reader: ExpertReader | None = None,
                 tag: str | None = None):
        self.index = index or SafetensorsIndex(model_dir)
        self.reader = reader or ExpertReader(self.index)
        self.layer = layer
        # the model's cache entries of this layer, in call order: one, or
        # one a visit for a looped stack (set at load)
        self.visits = [layer]
        self.tag = tag              # module path of a non-trunk block
        self.triples_loc = self.index.switch_triples(layer, tag=tag)
        # the layer's projections: gate / up / down, or gate+up / down
        self.projs = projs = tuple(self.triples_loc)
        self.qparams = {p: self.index.quant_params(self.triples_loc[p])
                        for p in projs}
        # parts present in this layer's tensors (affine: W/S/B; mxfp: W/S;
        # nvfp4 with a scale per expert: W/S/G)
        self.parts = tuple(pt for pt in PARTS
                           if pt in self.triples_loc[projs[0]])
        k_any = self.triples_loc[projs[0]]["weight"]
        self.n_experts = k_any.shape[0]
        self.expert_bytes = sum(loc.row_stride
                                for parts in self.triples_loc.values()
                                for loc in parts.values())
        if n_slots < 1:
            raise ValueError("n_slots must be >= 1")
        # never more slots than experts: gather_qmm's kernel choice depends
        # on the slab's size, and stock's holds exactly the layer's experts
        n_slots = min(n_slots, self.n_experts)
        self.n_slots = n_slots
        self.min_slots = 1    # resize() floor: the host sets the routed top-k
        self.act = None       # non-default activation, set at wrap time
        self.act_weights = False  # act takes the routing weights (v4.1)
        self.escales = None   # optional (gate_vec, out_vec), set at wrap time
        # the pipeline's hint for the NEXT switch call (one stream's layer):
        # .rows = the experts the stream read itself, .idx = its routing when
        # the caller already synced it (None: the switch syncs as usual)
        self.call_hint = None
        # what a block hands its NEXT one-token switch call to run on the GPU
        # while the call reads its experts: arrays that need the layer's
        # input but not its experts (Mistral 5: the mixer and the shared
        # expert, since its router reads the block's input). Dispatched right
        # after the routing sync; the block uses them as it would anyway, so
        # outputs do not change.
        self.during_reads = None

        self.pool = {p: {part: mx.zeros(
            (n_slots,) + self.triples_loc[p][part].shape[1:],
            dtype=_DTYPE[self.triples_loc[p][part].dtype])
            for part in self.parts} for p in projs}
        # expert -> slot, the least recently used first (the next to go)
        self.id2slot: OrderedDict[int, int] = OrderedDict()
        self.free = list(range(n_slots))
        # expert id -> slot, SENTINEL when absent; enables in-graph-free
        # vectorized remap in the wrapper (numpy take, no per-id dict walk)
        self.SENTINEL = np.uint32(0xFFFFFFFF)
        self.slot_table = np.full(self.n_experts, self.SENTINEL,
                                  dtype=np.uint32)
        self._slot_ver = 0
        self._sliced: set[tuple[str, str]] = set()
        # x -> the block's router logits (set at wrap time, None when the
        # router was not found): what rank() is given for a decode token
        self.router = None
        # True when _tap_router captures Linear router outputs directly in saw()
        self._tap_y = False
        # the router's input (or captured logits for Linear gates) at its last
        # one-token call while the pool ranks, taken once by router_logits()
        self.router_x = None
        self.router_y = None
        # rank(): each expert's worth from its router's logits (None until a
        # decode call ranks); over the first calls, how often the logits'
        # top-k was the routed set: too seldom and they are not this layer's
        # router (ranked = False, the pool stays LRU)
        self.worth = None
        self.ranked = True
        self._place = None    # this token's share of worth, by place
        self._decay = 0.0     # what a token leaves of the worth before it
        self._rank_for = None  # the (n_slots, k) those two were made for
        self._agree = 0.0
        self._probed = 0
        # tokens routed through the layer since rank() last ran (prefill,
        # decode while auto is below its floor): each ages the worth as a
        # ranked token does
        self.since_rank = 0
        # seconds this pool's reads take a decode token, averaged over the
        # last ~8 (note_reads: a plain step's blocking read, a pipelined
        # step's share of the drive's time): what "auto" eviction decides by
        self.fetch_avg = 0.0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.fetch_s = 0.0
        self.filled = 0       # experts fill() read, and its seconds
        self.fill_s = 0.0
        self.sweep_experts = 0   # expert-rows streamed by prefill sweeps
        self.sweep_resident = 0  # routed by a sweep, taken from the pool
        self.sweep_fetch_s = 0.0
        self.adopted = 0         # experts placed by prefill sweeps (no IO)
        self.next_layer_reads = 0   # read for this layer's next sweep early
        self.next_layer_used = 0    # of those, routed by that sweep

    def _take_slot_for(self, e: int) -> int:
        """A slot for e: a free one, else the least recently used expert's."""
        if self.free:
            slot = self.free.pop()
        else:
            old_id, slot = self.id2slot.popitem(last=False)
            self.slot_table[old_id] = self.SENTINEL
            self.evictions += 1
        self.id2slot[e] = slot
        self.slot_table[e] = slot
        self._slot_ver += 1
        return slot

    def rank(self, logits: np.ndarray, routed) -> None:
        """One decode token's router logits for this layer ([n_experts], any
        monotone-per-token scale: only their order is used) and the experts
        it routed. Updates every expert's worth, which ensure(routed=...)
        evicts by: an expert the router keeps placing just under its top-k
        is likelier to be routed soon than one it used a few tokens ago and
        now places low. Only which experts stay resident depends on it."""
        if not self.ranked:
            return
        order = np.argsort(logits)[::-1]
        k = len(routed)
        if self._probed < _RANK_PROBE:
            top = set(order[:k].tolist())
            self._agree += sum(e in top for e in routed) / k
            self._probed += 1
            if self._probed == _RANK_PROBE and \
                    self._agree < _RANK_MIN_AGREE * _RANK_PROBE:
                self.ranked, self.worth = False, None
                return
        if self._rank_for != (self.n_slots, k):
            self._rank_for = (self.n_slots, k)
            lo, hi = _RANK_HALF_LIFE
            half = min(max(_RANK_TOKENS * self.n_slots / k, lo), hi)
            self._decay = 0.5 ** (1.0 / half)
            self._place = (1.0 - self._decay) * np.exp(
                -np.arange(len(order), dtype=np.float32) / k)
            if self.worth is None:
                self.worth = np.zeros(len(order), dtype=np.float32)
        # this token, and those routed since the last rank, age the worth
        gap, self.since_rank = max(self.since_rank, 1), 0
        self.worth *= self._decay ** gap
        self.worth[order] += self._place

    def ranking(self) -> bool:
        """Whether a decode token's router logits are to rank this pool now:
        STREAMLX_EVICT=rank, or auto with the layer's reads slow enough to
        pay for ranking (fetch_avg)."""
        return (self.router is not None and self.ranked
                and (RANK_EVICT == "rank" or RANK_EVICT == "auto"
                     and self.fetch_avg >= RANK_MIN_FETCH_S))

    def saw(self, x, y=None) -> None:
        """The router was called on x (reported by the router itself, see
        integrate._tap_router): a one-token call is kept while the pool
        ranks, for router_logits(), whoever called the router (the block,
        the fused visit, a pipeline adapter) and whatever the experts are
        given. For Linear routers (_tap_y), the output logits `y` are kept
        directly to avoid a redundant router matmul."""
        if x.size == x.shape[-1] and self.ranking():
            if y is not None and self._tap_y:
                self.router_x, self.router_y = None, y
            else:
                self.router_x, self.router_y = x, None
        else:
            self.router_x = self.router_y = None

    def router_logits(self):
        """The router's logits (lazy, float32) for its last one-token input,
        or None; an input is taken once."""
        x, y = self.router_x, self.router_y
        self.router_x = self.router_y = None
        if y is not None:
            return y.astype(mx.float32)
        return None if x is None else self.router(x).astype(mx.float32)

    def note_reads(self, seconds: float, tokens: int = 1) -> None:
        """`tokens` decode tokens' reads of this layer took `seconds`
        (fetch_avg)."""
        a = 1.0 - (1.0 - _FETCH_WEIGHT) ** tokens
        self.fetch_avg += a * (seconds / tokens - self.fetch_avg)

    def _evict_lowest(self, n: int, keep) -> int:
        """Free up to n slots: those of the resident experts of the lowest
        worth, none of `keep` (experts a kernel in flight may read, or that
        are to stay). Returns how many it freed: fewer when keep holds the
        rest of the pool."""
        worth = np.where(self.slot_table == self.SENTINEL, np.inf, self.worth)
        worth[list(keep)] = np.inf
        n = min(n, int(np.isfinite(worth).sum()))
        if n <= 0:
            return 0
        for e in np.argpartition(worth, n - 1)[:n].tolist():
            self.free.append(self.id2slot.pop(e))
            self.slot_table[e] = self.SENTINEL
            self.evictions += 1
        self._slot_ver += 1
        return n

    def ensure(self, ids: list[int], wait=None, routed=None) -> list[int]:
        """Return slot ids for `ids` (touch order = given order).

        Misses are slot-assigned in order but FETCHED as one threaded
        batch, each range straight into its slot's memory (no array is built
        and no slot copy follows): what leaves is decided before any read
        starts. A batch whose read fails leaves none of its experts resident
        (forget) and raises. The slots it takes must be none a kernel in
        flight reads: the decode path touches its hits before calling, and a
        layer's earlier calls are evaluated by the time its routing is known.
        `wait`, when given, blocks on the batch's read futures in place of a
        plain wait (the decode path's GPU keepalive).
        `routed`: the current decode token's experts (those of `ids` and its
        hits). With it, and once rank() has run, the experts of the lowest
        worth leave instead of the least recently used.
        """
        if routed is not None and self.worth is not None:
            need = len({e for e in ids if e not in self.id2slot}) \
                - len(self.free)
            if need > 0:
                self._evict_lowest(need, routed)
        slots = []
        missing: list[int] = []
        for e in ids:
            if e in self.id2slot:
                self.id2slot.move_to_end(e)
                self.hits += 1
            else:
                self.misses += 1
                self._take_slot_for(e)
                missing.append(e)
            slots.append(self.id2slot[e])
        if missing:
            t0 = time.perf_counter()
            try:
                self.reader.read_into(self.slot_requests(missing), wait=wait)
            except BaseException:
                self.forget(missing)       # no read is still writing them
                raise
            self.fetch_s += time.perf_counter() - t0
        return slots

    def forget(self, ids) -> None:
        """Experts given slots whose read did not finish: the slots hold
        part of them, or what was there before, so the experts are not
        resident and the slots are free (the next use reads them again).
        Call it only once no read is writing those slots."""
        for e in ids:
            slot = self.id2slot.pop(e, None)
            if slot is not None:
                self.slot_table[e] = self.SENTINEL
                self.free.append(slot)
                self._slot_ver += 1

    def _fill_requests(self, pairs: list[tuple[int, int]],
                       target: dict) -> list:
        """reader.read_into's requests writing each (expert, row) into
        `target`; 1D per-expert vectors (nvfp4's global_scale) copy from RAM.
        Contiguous runs in both checkpoint and target merge into one view
        (split at reader.max_span so large fills still balance across workers)."""
        if not pairs:
            return []
        ordered = sorted(pairs)
        runs: list[tuple[int, int, int]] = []
        e0, r0 = ordered[0]
        cnt = 1
        for e, r in ordered[1:]:
            if e == e0 + cnt and r == r0 + cnt:
                cnt += 1
            else:
                runs.append((e0, r0, cnt))
                e0, r0, cnt = e, r, 1
        runs.append((e0, r0, cnt))

        max_span = self.reader.max_span
        reqs = []
        for proj in self.projs:
            for part in self.parts:
                loc, mem = (self.triples_loc[proj][part],
                            _storage(target[proj][part]))
                n = loc.row_stride
                if len(loc.shape) == 1:
                    vec = memoryview(self.reader._vector(loc)).cast("B")
                    for e, r, c in runs:
                        s, nb = r * n, c * n
                        mem[s:s + nb] = vec[e * n:e * n + nb]
                    continue
                step = max(1, max_span // n)
                for e, r, c in runs:
                    while c > 0:
                        k = min(c, step)
                        path, off, _ = loc.expert_range(e)
                        if k > 1:
                            loc.expert_range(e + k - 1)
                        nb = k * n
                        s = r * n
                        reqs.append((path, off, nb, mem[s:s + nb]))
                        e += k
                        r += k
                        c -= k
        return reqs

    def slot_requests(self, ids: list[int]) -> list:
        """reader.read_into's requests for experts that have their slots:
        each of their ranges, into its slot's memory. A part with one value
        an expert (nvfp4's global_scale) is copied from RAM here."""
        return self._fill_requests([(e, self.id2slot[e]) for e in ids],
                                   self.pool)

    def alloc_slab(self, n: int) -> dict:
        """An evaluated [n, ...] contiguous slab matching the pool's tensors,
        allocated on the CPU stream so it never stalls in-flight GPU work."""
        slab = {p: {part: mx.zeros(
            (n,) + self.triples_loc[p][part].shape[1:],
            dtype=_DTYPE[self.triples_loc[p][part].dtype],
            stream=mx.cpu)
            for part in self.parts} for p in self.projs}
        mx.eval([t for proj in slab.values() for t in proj.values()])
        return slab

    def slab_requests(self, ids: list[int], slab: dict) -> list:
        """reader.read_into's requests writing ids[i] into row i of `slab`."""
        return self._fill_requests([(e, i) for i, e in enumerate(ids)], slab)

    def read_slab(self, ids: list[int], slab: dict | None = None) -> dict:
        """Fill a contiguous [len(ids), ...] slab via coalesced preadv.

        When `slab` is provided (a recycled MLX slab), bytes read straight
        into its storage with zero copies. When `slab` is None, host buffers
        allocate lazily on the worker thread (zero memory for queued or
        cancelled futures, no zero-fill) and wrap into data-only mx.arrays
        (stored dtypes; call view_slab() on the compute thread for BF16)."""
        if slab is not None:
            reqs = self.slab_requests(ids, slab)
            try:
                self.reader.read_into(reqs, merge_gap=self.reader.merge_gap)
            finally:
                reqs.clear()
            return slab
        n = len(ids)
        host = {p: {part: np.empty(
            (n,) + self.triples_loc[p][part].shape[1:],
            dtype=_HOST_DTYPE[self.triples_loc[p][part].dtype])
            for part in self.parts} for p in self.projs}
        reqs = self.slab_requests(ids, host)
        try:
            self.reader.read_into(reqs, merge_gap=self.reader.merge_gap)
        finally:
            reqs.clear()
        out = {}
        for p in self.projs:
            hp = host.pop(p)
            out[p] = {part: mx.array(hp.pop(part)) for part in self.parts}
        return out

    def view_slab(self, slab: dict) -> dict:
        """Apply zero-copy model-dtype views (uint16 -> bfloat16) on the
        compute thread for a lazily allocated slab."""
        return {p: {part: (
            slab[p][part].view(mx.bfloat16)
            if self.triples_loc[p][part].dtype == "BF16"
            and slab[p][part].dtype != mx.bfloat16
            else slab[p][part])
            for part in self.parts} for p in self.projs}

    def resident(self, e: int) -> bool:
        return e in self.id2slot

    def holds_all(self) -> bool:
        """Every expert of the layer resident (fill, or a model that fits)."""
        return len(self.id2slot) >= self.n_experts

    def fill(self) -> int:
        """When the slots can hold every expert of the layer, read the ones
        not resident: a model whose experts all fit is read whole up front,
        as a resident load reads it, and its decoding never waits on the
        drive. Not counted as misses. Call it between requests, like
        resize(). Returns how many it read."""
        if self.n_slots < self.n_experts:
            return 0
        missing = [e for e in range(self.n_experts) if e not in self.id2slot]
        if not missing:
            return 0
        # Pop slots in ascending order so consecutive missing experts land in
        # consecutive slots and coalesce into single-buffer zero-copy reads.
        self.free.sort(reverse=True)
        for e in missing:
            self._take_slot_for(e)
        t0 = time.perf_counter()
        try:
            # Tiny GPU jobs while the fill reads: a GPU idle for a couple of
            # seconds lets macOS unwire the model, and the fill's page-cache
            # reads then push it into the compressor, which the first prefill
            # pays to undo (Inkling-2-Mini: 10-16 GiB, 1.6 s of 9.4).
            self.reader.read_into(self.slot_requests(missing),
                                  wait=keepalive_wait if KEEPALIVE else None)
        except BaseException:
            self.forget(missing)       # no read is still writing them
            raise
        self.fill_s += time.perf_counter() - t0
        self.filled += len(missing)
        return len(missing)

    def resize(self, n_slots: int) -> int:
        """Change the slot count, within [min_slots, the layer's experts].
        Fewer slots: the least recently used experts lose theirs and the
        rest move into the first slots; more: free slots are added. Kept
        experts' bytes are copied unchanged and only which experts are
        resident changes, so outputs don't. Call it with nothing in flight
        on the pool (between requests). Returns the new count."""
        n = max(self.min_slots, min(int(n_slots), self.n_experts))
        if n == self.n_slots and not self._sliced:
            return n
        if not self.id2slot:
            # Empty pool: replace one tensor at a time (no concatenation copy,
            # transient peak bounded to a single tensor). On a mid-resize
            # failure, bring every projection/part to a single consistent slot
            # count so an immediate forward succeeds without retrying resize().
            old_n = self.n_slots
            done: list[tuple[str, str]] = []
            try:
                for proj in self.projs:
                    for part in self.parts:
                        if ((proj, part) not in self._sliced
                                and self.pool[proj][part].shape[0] == n):
                            continue
                        loc = self.triples_loc[proj][part]
                        a = mx.zeros((n,) + loc.shape[1:],
                                     dtype=_DTYPE[loc.dtype])
                        mx.eval(a)
                        self.pool[proj][part] = a
                        self._sliced.discard((proj, part))
                        done.append((proj, part))
            except BaseException:
                if done:
                    avail = old_n if n > old_n else n
                    if n > old_n:
                        for proj, part in done:
                            loc = self.triples_loc[proj][part]
                            try:
                                a = mx.zeros((avail,) + loc.shape[1:],
                                             dtype=_DTYPE[loc.dtype])
                                mx.eval(a)
                                self.pool[proj][part] = a
                                self._sliced.discard((proj, part))
                            except BaseException:
                                break
                    for proj in self.projs:
                        for part in self.parts:
                            t = self.pool[proj][part]
                            if t.shape[0] > avail:
                                v = t[:avail]
                                try:
                                    mx.eval(v)
                                except BaseException:
                                    pass
                                self.pool[proj][part] = v
                                self._sliced.add((proj, part))
                    self.n_slots = avail
                    self.free = list(range(avail))
                    self._slot_ver += 1
                raise
            self.free = list(range(n))
            self.n_slots = n
            self._slot_ver += 1
            return n
        if n < self.n_slots:
            for e in list(self.id2slot)[:max(0, len(self.id2slot) - n)]:
                self.id2slot.pop(e)
                self.slot_table[e] = self.SENTINEL
                self.evictions += 1
            used = {slot: e for e, slot in self.id2slot.items()}
            free = [t for t in range(n) if t not in used]
            src = list(range(n))
            for slot, e in used.items():
                if slot >= n:              # into a free slot below n
                    t = free.pop()
                    src[t] = slot
                    self.id2slot[e] = t    # keeps its place in the LRU order
                    self.slot_table[e] = t
            idx = mx.array(src, dtype=mx.uint32)
            for proj in self.projs:
                for part in self.parts:
                    a = mx.take(self.pool[proj][part], idx, axis=0)
                    mx.eval(a)
                    self.pool[proj][part] = a
                    self._sliced.discard((proj, part))
            self.free = free
            self._slot_ver += 1
        elif n == self.n_slots:
            idx = mx.arange(n, dtype=mx.uint32)
            for proj, part in list(self._sliced):
                a = mx.take(self.pool[proj][part], idx, axis=0)
                mx.eval(a)
                self.pool[proj][part] = a
                self._sliced.discard((proj, part))
        else:
            add = n - self.n_slots
            for proj in self.projs:
                for part in self.parts:
                    old = self.pool[proj][part]
                    a = mx.concatenate(
                        [old, mx.zeros((add,) + old.shape[1:],
                                       dtype=old.dtype)])
                    mx.eval(a)
                    self.pool[proj][part] = a
                    self._sliced.discard((proj, part))
            self.free.extend(range(self.n_slots, n))
        self.n_slots = n
        return n

    def touch(self, ids: list[int]) -> None:
        """Mark resident experts most-recently-used (hit accounting only).

        The overlap path touches hits before fetching misses, so a same-step
        eviction can never reclaim a slot the GPU is still reading. Eviction
        decisions match plain `ensure` whenever n_slots >= 2k (every real
        budget); below that, touch-first merely avoids a double fetch.
        """
        for e in ids:
            self.id2slot.move_to_end(e)
            self.hits += 1

    def adopt(self, e: int, arrays: dict) -> None:
        """Place expert e's already-read arrays ({(e, proj, part): array}, as
        the reader builds them) into a slot without IO: their bytes are
        copied into the slot's memory, as ensure() reads them there.

        Used by the prefill sweep to warm the pool from data that just
        streamed through a mini-pool, and by the pipeline for what a step
        read. LRU semantics mirror ensure() (evicts the LRU head when full);
        no hit/miss accounting — adoptions are free. As for ensure(), no
        kernel in flight may read the slot taken.
        """
        if e in self.id2slot:
            self.id2slot.move_to_end(e)
            slot = self.id2slot[e]
        else:
            slot = self._take_slot_for(e)
        self.adopted += 1
        for proj in self.projs:
            for part in self.parts:
                src = memoryview(arrays[(e, proj, part)]).cast("B")
                s = slot * len(src)
                _storage(self.pool[proj][part])[s:s + len(src)] = src

    def adopt_row(self, e: int, slab: dict, row: int) -> None:
        """Place expert e from row `row` of a contiguous mini-slab into a pool
        slot without IO (prefill sweep warming)."""
        if e in self.id2slot:
            self.id2slot.move_to_end(e)
            slot = self.id2slot[e]
        else:
            slot = self._take_slot_for(e)
        self.adopted += 1
        for proj in self.projs:
            for part in self.parts:
                n = self.triples_loc[proj][part].row_stride
                src = _storage(slab[proj][part])[row * n:(row + 1) * n]
                _storage(self.pool[proj][part])[slot * n:(slot + 1) * n] = src

    def reset_stats(self) -> None:
        self.hits = self.misses = self.evictions = 0
        self.fetch_s = 0.0
        self.sweep_experts = 0
        self.sweep_resident = 0
        self.sweep_fetch_s = 0.0
        self.adopted = 0
        self.next_layer_reads = self.next_layer_used = 0

    @property
    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "evictions": self.evictions,
                "miss_rate": self.misses / total if total else 0.0,
                "fetch_s": round(self.fetch_s, 4),
                "sweep_experts": self.sweep_experts,
                "sweep_fetch_s": round(self.sweep_fetch_s, 4),
                "adopted": self.adopted,
                "next_layer_reads": self.next_layer_reads,
                "next_layer_used": self.next_layer_used,
                "bytes_read": self.reader.bytes_read,
                "reads": self.reader.reads}
