"""pread-based expert fetcher with range coalescing.

The miss path: MLX lazy loading is tensor-granular, so expert rows are read
directly by byte range. Coalescing: requests are planned per shard, sorted by
offset, and merged into spans when adjacent or within merge_gap; spans are
read concurrently by a small thread pool (latency hiding for the many small
scales/biases rows — the device is throughput-flat across queue depths but
small reads are latency-bound).

F_NOCACHE is set as declared intent, but reads populate the page cache
anyway (macOS 26.3) — a free reclaimable second level.
"""

from __future__ import annotations

import fcntl
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as _all_done
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from .stindex import SafetensorsIndex, TensorLoc

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)
_SCRATCH = threading.local()
# A merged span is read through the per-worker scratch and copied out, so
# merging stops at this size (one range alone, up to max_span, reads
# straight into its buffer): bounds each worker's scratch and the copies.
_MERGE_MAX = 2 * 1024 * 1024


def _scratch(n: int) -> memoryview:
    """Per-worker scratch view for reading a multi-piece span in one preadv."""
    buf = getattr(_SCRATCH, "buf", None)
    if buf is None or len(buf) < n:
        buf = _SCRATCH.buf = bytearray(n)
    return memoryview(buf)[:n]


def open_nocache(path) -> int:
    """A read-only fd with the page cache and read-ahead turned off."""
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        fcntl.fcntl(fd, F_RDAHEAD, 0)
    except OSError:
        pass
    return fd


_NP_VIEW = {"U8": np.uint8, "U32": np.uint32, "BF16": np.uint16,
            "F16": np.float16, "F32": np.float32}
_MX_VIEW = {"BF16": mx.bfloat16}


class ExpertReader:
    """Reads expert rows of stacked switch tensors; batch-coalescing planner."""

    def __init__(self, index: SafetensorsIndex, workers: int = 6,
                 merge_gap: int = 64 * 1024, max_span: int = 16 * 1024 * 1024):
        self.index = index
        self.merge_gap = merge_gap
        self.max_span = max_span
        self._fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self._vec_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._workers = workers
        self._ex = ThreadPoolExecutor(max_workers=workers)
        self.bytes_read = 0      # actual bytes off the device (incl. gap waste)
        self.reads = 0           # preads issued (post-merge)
        self._vectors: dict[str, np.ndarray] = {}   # tensor name -> its values

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is not None:
            return fd
        with self._fd_lock:
            fd = self._fds.get(path)
            if fd is None:
                fd = self._fds[path] = open_nocache(path)
            return fd

    # -- planning ------------------------------------------------------------

    def _balance(self, items, size_fn) -> list[list]:
        """Greedy longest-first assignment of items into up to _workers buckets."""
        buckets: list = [[] for _ in range(self._workers)]
        loads = [0] * self._workers
        for item in sorted(items, key=lambda x: -size_fn(x)):
            i = loads.index(min(loads))
            buckets[i].append(item)
            loads[i] += size_fn(item)
        return [b for b in buckets if b]

    def _plan(self, requests):
        """requests: [(key, path, off, n)] -> spans [(path, off, n, members)]
        with members = [(key, rel_off, n)]. Merges adjacent/near ranges."""
        spans = []
        for key, path, off, n in sorted(requests, key=lambda r: (r[1], r[2])):
            if spans:
                s_path, s_off, s_n, members = spans[-1]
                gap = off - (s_off + s_n)
                if (path == s_path and 0 <= gap <= self.merge_gap
                        and (off + n) - s_off <= self.max_span):
                    spans[-1] = (s_path, s_off, (off + n) - s_off,
                                 members + [(key, off - s_off, n)])
                    continue
            spans.append((path, off, n, [(key, 0, n)]))
        return spans

    def _plan_into(self, requests, merge_gap: int = 0):
        """requests: [(path, off, n, buf)] -> spans [(path, off, n, items)]
        where each item is a writable view or an int gap length to skip.
        Adjacent ranges (and gaps <= merge_gap) coalesce into one span read
        with a single preadv, up to _MERGE_MAX bytes."""
        spans = []
        for path, off, n, buf in sorted(requests, key=lambda r: (r[0], r[1])):
            if spans:
                s_path, s_off, s_n, items = spans[-1]
                gap = off - (s_off + s_n)
                if (path == s_path and 0 <= gap <= merge_gap
                        and (off + n) - s_off <= min(self.max_span,
                                                     _MERGE_MAX)):
                    if gap > 0:
                        items.append(gap)
                    items.append(buf)
                    spans[-1] = (s_path, s_off, (off + n) - s_off, items)
                    continue
            spans.append((path, off, n, [buf]))
        return spans

    def read_ranges(self, requests, convert, wait=None) -> dict:
        """[(key, path, off, n)] -> {key: convert(key, view of its n bytes)}.
        convert runs on the reading thread right after its span arrives (the
        expert arrays are built off the compute thread). `wait`, when given,
        is called with the read futures before they are harvested (it must
        return only once all of them are done)."""
        spans = self._plan(requests)

        def read_span(span):
            path, off, n, members = span
            buf = os.pread(self._fd(path), n, off)
            if len(buf) != n:
                raise OSError(f"short read {len(buf)}/{n} at {off} of {path}")
            view = memoryview(buf)             # the bytes go once converted
            return n, {key: convert(key, view[rel:rel + m])
                       for key, rel, m in members}

        def read_bucket(bucket):
            return [read_span(s) for s in bucket]

        out: dict = {}

        def harvest(results):
            bytes_tot = reads_tot = 0
            for n, conv in results:
                bytes_tot += n
                reads_tot += 1
                out.update(conv)
            with self._stats_lock:
                self.bytes_read += bytes_tot
                self.reads += reads_tot

        if len(spans) > self._workers:
            # One task per worker, not per span: a decode run makes tens of
            # thousands of small batched reads, and per-future executor
            # overhead was a few milliseconds per batch. Greedy longest-first
            # balancing keeps the buckets even; the device sees the same
            # spans at the same depth.
            futs = [self._ex.submit(read_bucket, b)
                    for b in self._balance(spans, lambda sp: sp[2])]
            if wait is not None:
                wait(futs)
            for fut in futs:
                harvest(fut.result())
            return out
        futs = [self._ex.submit(read_span, s) for s in spans]
        if wait is not None:
            wait(futs)
        for fut in futs:
            harvest([fut.result()])
        return out

    def read_into(self, requests, wait=None, merge_gap: int = 0) -> None:
        """[(path, off, n, buffer)]: each range read into `buffer`, a writable
        byte view of the n bytes it belongs in. Contiguous ranges (and gaps <=
        merge_gap) coalesce into one single-buffer preadv: single-piece spans
        read straight into `buffer` (zero copy), while multi-piece spans read
        once into per-thread scratch and copy out each piece (F_NOCACHE on
        macOS serializes multi-iovec preadv as one device read per iovec).
        Returns once all are in; `wait` as in read_ranges. When a read fails
        (or `wait` raises) it raises only once no range is still being written:
        what the buffers hold then is the caller's to throw away."""
        if not requests:
            return
        spans = self._plan_into(requests, merge_gap)

        def read_span(span):
            path, off, n, items = span
            one = len(items) == 1
            buf = items[0] if one else _scratch(n)
            got = os.preadv(self._fd(path), [buf], off)
            if got != n:
                raise OSError(f"short read {got}/{n} at {off} of {path}")
            if not one:
                pos = 0
                for x in items:
                    if isinstance(x, int):
                        pos += x
                    else:
                        x[:] = buf[pos:pos + len(x)]
                        pos += len(x)
            return n, 1

        def read_bucket(bucket):
            tot = 0
            for sp in bucket:
                n, _ = read_span(sp)
                tot += n
            return tot, len(bucket)

        if len(spans) > self._workers:
            futs = [self._ex.submit(read_bucket, b)
                    for b in self._balance(spans, lambda sp: sp[2])]
        else:
            futs = [self._ex.submit(read_span, sp) for sp in spans]
        try:
            if wait is not None:
                wait(futs)
            bytes_tot = reads_tot = 0
            for fut in futs:
                n, reads = fut.result()
                bytes_tot += n
                reads_tot += reads
            with self._stats_lock:
                self.bytes_read += bytes_tot
                self.reads += reads_tot
        except BaseException:
            _all_done(futs)        # the other buckets write on until done
            raise

    # -- expert-level API ----------------------------------------------------

    @staticmethod
    def _stored(raw: memoryview, loc: TensorLoc) -> mx.array:
        """The bytes as an mx array of their stored dtype: a data-only array
        (no op), safe to build on any thread."""
        return mx.array(np.frombuffer(raw, dtype=_NP_VIEW[loc.dtype])
                        .reshape(loc.shape[1:]))

    @staticmethod
    def _viewed(arr: mx.array, loc: TensorLoc) -> mx.array:
        """The model dtype view (bf16 is stored as uint16): a lazy op, so it
        is made on the thread that builds the compute graph."""
        return arr.view(_MX_VIEW[loc.dtype]) if loc.dtype in _MX_VIEW else arr

    def read_experts_arrays(self, layer_triples: dict, ids: list[int],
                            wait=None) -> dict:
        """{(e, proj, part): mx.array of the stored dtype} — one coalesced
        batch, each tensor built from its bytes on the thread that read them,
        so the copy overlaps the other reads instead of following them on the
        compute thread. Safe from any thread (no ops are created)."""
        requests, locs, small = [], {}, {}
        for e in ids:
            for proj, parts in layer_triples.items():
                for part, loc in parts.items():
                    if len(loc.shape) == 1:
                        small[(e, proj, part)] = mx.array(self._vector(loc)[e])
                        continue
                    path, off, n = loc.expert_range(e)
                    requests.append(((e, proj, part), path, off, n))
                    locs[(e, proj, part)] = loc
        out = self.read_ranges(
            requests, lambda key, view: self._stored(view, locs[key]), wait)
        out.update(small)
        return out

    def _vector(self, loc: TensorLoc) -> np.ndarray:
        """A tensor with one value per expert (nvfp4's global_scale), read
        whole the first time and kept."""
        v = self._vectors.get(loc.name)
        if v is not None:
            return v
        if loc.derived:
            raise RuntimeError(f"{loc.name}: its values are computed at load "
                               "and were not handed to the reader")
        with self._vec_lock:
            v = self._vectors.get(loc.name)
            if v is None:
                n = loc.shape[0] * loc.row_stride
                raw = os.pread(self._fd(loc.path), n, loc.abs_start)
                if len(raw) != n:
                    raise OSError(f"short read of {loc.name}")
                v = self._vectors[loc.name] = np.frombuffer(
                    raw, dtype=_NP_VIEW[loc.dtype])
            return v

    def experts_from_arrays(self, layer_triples: dict, ids: list[int],
                            arrays: dict) -> dict:
        """{e: {proj: {part: mx.array}}} from read_experts_arrays: the dtype
        views only. Must run on the thread that will build the compute graph."""
        return {e: {proj: {part: self._viewed(arrays[(e, proj, part)], loc)
                           for part, loc in parts.items()}
                    for proj, parts in layer_triples.items()}
                for e in ids}

    def reset_stats(self) -> None:
        with self._stats_lock:
            self.bytes_read = 0
            self.reads = 0

    def close(self) -> None:
        self._ex.shutdown(wait=True)
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class RowReader:
    """Row reads of a lookup table kept as several tensors (an mlx-vlm row
    store's `_shards` [(first row, end, {name: memmap})] and `_tensor_names`)
    as one pread per row and tensor, of exactly its bytes, on a thread pool.
    Qwen3.8's and Qwen4's n-gram tables (a row: 80 B of Q4 weight, 10 B of
    scales, 10 B of biases) and DeepSeek-V4.1's Engram tables (128 + 16 + 16
    B) keep a row in three tensors, so their memory maps fault three 16 KB
    pages a row, one at a time; the same bytes, read in parallel, each row
    once a call. A call returns a tuple of numpy rows (Qwen's store), or with
    `views` ({name: MLX dtype}) {name: MLX rows shaped like the ids} (the
    Engram store). ahead() starts the reads of rows a later call asks for, off
    the compute thread; up to AHEAD of them stay (a pipelined step's tokens
    start theirs one by one). A call they serve forgets the ones started
    before it (earlier calls', a Qwen prompt chunk's ~7 MB), and one whose
    reads failed, so that a later call reads again."""

    _ex = None
    AHEAD = 8

    def __init__(self, store, workers: int = 32, views: dict | None = None):
        self._ahead = deque(maxlen=self.AHEAD)  # (sorted ids, rows, reads)
        self.names, self.views = tuple(store._tensor_names), views
        self._lock = threading.Lock()
        self._closed = False
        self._inflight: set = set()
        if RowReader._ex is None:
            RowReader._ex = ThreadPoolExecutor(max_workers=workers,
                                               thread_name_prefix="rows")
        self.workers = workers
        fds, self.starts, self.parts = {}, [], []
        try:
            for start, _end, arrays in store._shards:
                parts = []
                for name in store._tensor_names:
                    a = arrays[name]
                    fd = fds.get(a.filename)
                    if fd is None:
                        fd = fds[a.filename] = open_nocache(a.filename)
                    parts.append((fd, a.offset, a.shape[1] * a.dtype.itemsize,
                                  a.dtype))
                self.starts.append(start)
                self.parts.append(parts)
        except BaseException:
            for fd in fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        self.starts = np.array(self.starts)
        self.rows = store._shards[-1][1] if store._shards else 0
        self.cols = [arrays[name].shape[1] for name in store._tensor_names]
        self._fds = list(fds.values())

    def _forget(self, fut) -> None:
        with self._lock:
            self._inflight.discard(fut)

    def close(self) -> None:
        """Stop accepting work, drain all outstanding reads, then close the
        shard file descriptors opened by this reader."""
        with self._lock:
            self._closed = True
            self._ahead.clear()
            pending = list(self._inflight)
            fds, self._fds = self._fds, []
        if pending:
            _all_done(pending)
            # wait() returns before the futures' done-callbacks (_forget) have
            # run: drop them here, so a closed reader holds no read
            with self._lock:
                self._inflight.difference_update(pending)
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def _start(self, ids):
        """(rows, reads): the arrays the rows of `ids` are being read into."""
        shard = np.searchsorted(self.starts, ids, side="right") - 1
        local = (ids - self.starts[shard]).tolist()
        shard = shard.tolist()
        outs = [np.empty((ids.size, c), p[3])
                for c, p in zip(self.cols, self.parts[0])]

        def read(lo, hi):
            for i in range(lo, hi):
                for out, (fd, off, n, _dt) in zip(outs, self.parts[shard[i]]):
                    view = memoryview(out[i]).cast("B")
                    base = off + local[i] * n
                    pos = 0
                    while pos < n:
                        got = os.preadv(fd, [view[pos:]], base + pos)
                        if got <= 0:
                            raise OSError(f"short row read {pos}/{n}")
                        pos += got

        step = max(1, -(-ids.size // (4 * self.workers)))
        futs = []
        try:
            with self._lock:
                if self._closed:
                    raise ValueError("I/O operation on closed row reader")
                try:
                    for lo in range(0, ids.size, step):
                        futs.append(self._ex.submit(
                            read, lo, min(ids.size, lo + step)))
                finally:
                    self._inflight.update(futs)
        finally:
            for f in futs:
                f.add_done_callback(self._forget)
        return outs, futs

    def _drop_ahead(self, e, before: bool) -> None:
        """Drop read-ahead `e`, or (before) the ones started before it; gone
        already (closed, AHEAD newer ones) is fine."""
        with self._lock:
            i = next((i for i, x in enumerate(self._ahead) if x is e), None)
            if i is not None and before:
                for _ in range(i):
                    self._ahead.popleft()
            elif i is not None:
                del self._ahead[i]

    def ahead(self, row_ids) -> None:
        ids = np.unique(np.asarray(row_ids, dtype=np.int64).reshape(-1))
        outs, reads = self._start(ids)
        with self._lock:
            if not self._closed:
                self._ahead.append((ids, outs, reads))

    def __call__(self, row_ids):
        with self._lock:
            if self._closed:
                raise ValueError("I/O operation on closed row reader")
            entries = list(self._ahead)
        if isinstance(row_ids, slice):          # to_quantized's row ranges
            row_ids = np.arange(*row_ids.indices(self.rows))
        shape = np.shape(row_ids)
        ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        for e in reversed(entries):                     # the newest first
            have, outs, reads = e
            if ids.size and have.size:
                at = np.minimum(np.searchsorted(have, ids), have.size - 1)
                if (have[at] == ids).all():
                    break
        else:
            e = None
            # a row asked for twice (a repeated n-gram) is read once: these
            # reads skip the page cache, which the memory maps' second fault
            # would hit
            have, at = np.unique(ids, return_inverse=True)
            outs, reads = self._start(have)
        try:
            for f in reads:
                f.result()
        except BaseException:
            if e is not None:
                self._drop_ahead(e, before=False)
            raise
        if e is not None:
            self._drop_ahead(e, before=True)
        rows = tuple(o[at] for o in outs)
        if self.views is None:
            return rows
        return {name: mx.array(r.reshape(*shape, r.shape[-1])).view(
                    self.views[name], stream=mx.cpu)
                for name, r in zip(self.names, rows)}


def install_rows(stores) -> None:
    """RowReader as the row reads (_read_rows) of mlx-vlm's memory-mapped
    lookup tables: Qwen3.8's and Qwen4's n-gram stores without a row cache or
    an interleaved copy, and DeepSeek-V4.1's Engram embeddings. Others are
    left as they are; on a failure the readers opened so far are closed."""
    opened = []
    try:
        for s in stores:
            if hasattr(s, "_shards"):           # Qwen's n-gram store
                if (getattr(s, "cache_rows", None) != 0
                        or getattr(s, "_interleaved", 0) is not None):
                    continue
                r = RowReader(s)
            elif isinstance(getattr(s, "_arrays", None), dict):   # Engram's
                names = tuple(s._arrays)
                r = RowReader(SimpleNamespace(
                    _tensor_names=names, _shards=[
                        (0, len(s._arrays[names[0]]), s._arrays)]),
                    views=s._dtypes)
            else:
                continue
            opened.append(r)
            object.__setattr__(s, "_read_rows", r)
    except BaseException:
        for r in opened:
            r.close()
        raise


def reader_of(store) -> RowReader | None:
    """The RowReader a lookup table reads its rows by, if any."""
    r = getattr(store, "_read_rows", None)
    return r if isinstance(r, RowReader) else None


def close_rows(stores) -> None:
    """Close the RowReaders of these lookup tables (idempotent)."""
    for s in stores:
        r = reader_of(s)
        if r is not None:
            r.close()
