"""A failed expert read must leave no expert resident: an expert is in a
pool only once its bytes are. Pools that can hold every expert read them all
when sized, and decoding then reads nothing."""
import errno
import os
import unittest
from unittest import mock

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

import toy
from streamlx.integrate import StreamingSwitchGLU, resize_pools
from streamlx.pipeline import PipelinedDecoder
from streamlx.pipeline_adapters import adapter_for
from streamlx.pool import all_held

N, PROMPT = 24, toy.prompt()


class _Fail:
    """A read call that fails its n-th call (once): EIO, or a short read."""

    def __init__(self, real, n, short=False):
        self.real, self.n, self.short = real, n, short
        self.calls, self.fired = 0, False

    def __call__(self, fd, arg, off):
        self.calls += 1
        if self.calls == self.n and not self.fired:
            self.fired = True
            if not self.short:
                raise OSError(errno.EIO, "injected read failure")
            return self.real(fd, [memoryview(arg[0])[:1]], off)
        return self.real(fd, arg, off)


class ReadFailure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()
        cls.seq, cls.want = toy.greedy(cls.ck.ref, PROMPT, N)

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_ensure(self):
        for short in (False, True):
            with self.subTest(short=short):
                _, pools = self.ck.streaming(8)
                pool = pools[0]
                pool.ensure(list(range(8)))          # full of real experts
                ids = [20, 21, 22]
                hook = _Fail(os.preadv, 4, short)
                with mock.patch("os.preadv", hook):
                    with self.assertRaises(OSError):
                        pool.ensure(ids)
                self.assertTrue(hook.fired)
                self.assertEqual([e for e in ids if pool.resident(e)], [])
                self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
                reads = pool.reader.reads
                pool.ensure(ids)                     # the retry reads again
                self.assertGreater(pool.reader.reads, reads)
                self.assertTrue(all(pool.resident(e) for e in ids))
                self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])

    def decoder(self, m, pools, K):
        ad = adapter_for(m, None)
        cache = make_prompt_cache(m)
        mx.eval(m(mx.array([PROMPT]), cache=cache))
        return ad, PipelinedDecoder(ad, pools, ad.views(cache), k_max=K,
                                    adaptive=False, self_gate=False)

    def test_pipelined_step(self):
        # reads into slots go through os.preadv, reads as arrays (no slot
        # to give: 4 slots, 4 streams) through os.pread
        for slots, K, call, nth in ((8, 3, "preadv", 5), (8, 3, "preadv", 40),
                                    (4, 4, "preadv", 23), (4, 4, "pread", 2),
                                    (4, 4, "pread", 9)):
            with self.subTest(slots=slots, K=K, call=call, nth=nth):
                m, pools = self.ck.streaming(slots)
                ad, dec = self.decoder(m, pools, K)
                hook = _Fail(getattr(os, call), nth)
                with mock.patch(f"os.{call}", hook):
                    with self.assertRaises(OSError):
                        for i in range(0, N, K):
                            dec.step(self.seq[i:i + K], len(PROMPT) + i)
                self.assertTrue(hook.fired)
                self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
                # the same pools, a new cache: the decode is the stock model's
                ad, dec = self.decoder(m, pools, K)
                same = 0
                for i in range(0, N, K):
                    _, hid, _ = dec.step(self.seq[i:i + K], len(PROMPT) + i)
                    for j, h in enumerate(hid):
                        same += bool(mx.array_equal(ad.logits(h)[0, -1],
                                                    self.want[i + j]))
                self.assertEqual(same, N)
                self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])



class WholeModel(unittest.TestCase):
    """resize_pools with room for every expert reads them all (fill): the
    model is read whole up front, as a resident load reads it, decoding then
    reads nothing, maps its routing to slots on the GPU (no host sync) and
    gives the stock logits bit for bit. Pools short of their experts read
    nothing up front."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()
        cls.seq, cls.want = toy.greedy(cls.ck.ref, PROMPT, N)

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_fits(self):
        m, pools = self.ck.streaming(8)
        reader = next(iter(pools.values())).reader
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        b0 = reader.bytes_read
        resize_pools(pools, every)
        self.assertEqual(reader.bytes_read - b0, every)
        for p in pools.values():
            self.assertEqual(sorted(p.id2slot), list(range(p.n_experts)))
            self.assertEqual(p.misses, 0)
        self.assertTrue(all_held(pools))
        self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
        b1 = reader.bytes_read
        # no call's routing goes through the host
        with mock.patch.object(StreamingSwitchGLU, "_remap",
                               side_effect=AssertionError("host remap")):
            seq, logits = toy.greedy(m, PROMPT, N)
        self.assertEqual(reader.bytes_read, b1)
        self.assertEqual(seq, self.seq)
        for got, want in zip(logits, self.want):
            self.assertTrue(mx.array_equal(got, want))

    def test_sized_without_reading(self):
        """fill=False sizes the pools and reads nothing (a size about to
        change); the next sizing reads."""
        _, pools = self.ck.streaming(8)
        reader = next(iter(pools.values())).reader
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        b0 = reader.bytes_read
        self.assertEqual(resize_pools(pools, every, fill=False), every)
        self.assertEqual(reader.bytes_read, b0)
        self.assertFalse(all_held(pools))
        resize_pools(pools, every)
        self.assertEqual(reader.bytes_read - b0, every)
        self.assertTrue(all_held(pools))

    def test_rows_by_expert(self):
        """A several-row call over held pools runs its picks in slot order
        (the same kernel, fewer cold reads): stock's logits bit for bit."""
        m, _ = self.ck.held()
        rows = mx.array([PROMPT[:5]])                 # 5 rows a call
        want = self.ck.ref(rows, cache=make_prompt_cache(self.ck.ref))
        with mock.patch.object(StreamingSwitchGLU, "_by_expert", autospec=True,
                               side_effect=StreamingSwitchGLU._by_expert) as spy, \
                mock.patch.object(StreamingSwitchGLU, "_remap",
                                  side_effect=AssertionError("host")):
            got = m(rows, cache=make_prompt_cache(m))
            mx.eval(got)
        self.assertTrue(spy.called)
        self.assertTrue(mx.array_equal(got, want))

    def test_short(self):
        _, pools = self.ck.streaming(8)
        reader = next(iter(pools.values())).reader
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        b0 = reader.bytes_read
        resize_pools(pools, every // 2)
        self.assertEqual(reader.bytes_read, b0)
        self.assertTrue(all(p.n_slots < p.n_experts for p in pools.values()))
        self.assertFalse(all_held(pools))


class ReadIntoCoalesce(unittest.TestCase):
    """read_into coalesces contiguous and near-contiguous ranges into
    single-buffer preadv calls without corrupting destination buffers."""

    def test_contiguous_and_gap_merge(self):
        import tempfile
        from streamlx.reader import ExpertReader

        data = bytes((i * 131 + 7) & 0xFF for i in range(256 * 1024))
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
            path = f.name
        try:
            reader = ExpertReader(index=None, workers=4, merge_gap=4096)
            try:
                # default merge_gap=0: only contiguous ranges merge (0 waste)
                ranges = [(0, 1000), (1000, 1500), (4000, 1000), (20000, 1000)]
                bufs = [bytearray(n) for _, n in ranges]
                reqs = [(path, off, n, memoryview(b))
                        for (off, n), b in zip(ranges, bufs)]
                reader.read_into(reqs)
                self.assertEqual(reader.reads, 3)
                self.assertEqual(reader.bytes_read, 4500)
                for (off, n), b in zip(ranges, bufs):
                    self.assertEqual(bytes(b), data[off:off + n])

                # merge_gap=4096: also coalesces the 1500-byte gap via scratch
                reader.reset_stats()
                bufs2 = [bytearray(n) for _, n in ranges]
                reqs2 = [(path, off, n, memoryview(b))
                         for (off, n), b in zip(ranges, bufs2)]
                reader.read_into(reqs2, merge_gap=4096)
                self.assertEqual(reader.reads, 2)
                self.assertEqual(reader.bytes_read, 5000 + 1000)
                for (off, n), b in zip(ranges, bufs2):
                    self.assertEqual(bytes(b), data[off:off + n])
            finally:
                reader.close()
        finally:
            os.unlink(path)

    def test_spans_read_with_one_buffer(self):
        """Every preadv uses a single buffer (F_NOCACHE on macOS serializes
        multi-iovec reads); single-piece spans still read zero-copy directly
        into the caller's buffer."""
        import tempfile
        from streamlx.reader import ExpertReader

        data = bytes((i * 131 + 7) & 0xFF for i in range(64 * 1024))
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
            path = f.name
        try:
            reader = ExpertReader(index=None, workers=2, merge_gap=4096)
            try:
                ranges = [(0, 1000), (1000, 1500), (4000, 1000), (20000, 1000)]
                bufs = [bytearray(n) for _, n in ranges]
                views = [memoryview(b) for b in bufs]
                reqs = [(path, off, n, v)
                        for (off, n), v in zip(ranges, views)]
                seen: list[tuple[int, int, object]] = []
                real_preadv = os.preadv

                def spy(fd, iovs, off):
                    seen.append((off, len(iovs), iovs[0]))
                    return real_preadv(fd, iovs, off)

                with mock.patch("os.preadv", spy):
                    reader.read_into(reqs, merge_gap=4096)

                seen.sort(key=lambda t: t[0])
                self.assertEqual([n_iov for _, n_iov, _ in seen], [1, 1])
                # Single-piece span at 20000 reads straight into caller's view
                self.assertIs(seen[1][2], views[3])
                for (off, n), b in zip(ranges, bufs):
                    self.assertEqual(bytes(b), data[off:off + n])
            finally:
                reader.close()
        finally:
            os.unlink(path)

    def test_merged_spans_capped(self):
        """A merged span is read through the per-worker scratch, so merging
        stops at _MERGE_MAX: adjacent ranges that together exceed it read
        zero-copy into their own buffers, while smaller ones still merge."""
        import tempfile
        from streamlx.reader import _MERGE_MAX, ExpertReader

        big, small = _MERGE_MAX // 2 + 4096, 64 * 1024
        ranges = [(0, big), (big, big)] + [
            (2 * big + 4096 + i * small, small) for i in range(4)]
        data = os.urandom(ranges[-1][0] + small)
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
            path = f.name
        try:
            reader = ExpertReader(index=None, workers=2)
            try:
                bufs = [bytearray(n) for _, n in ranges]
                views = [memoryview(b) for b in bufs]
                reqs = [(path, off, n, v)
                        for (off, n), v in zip(ranges, views)]
                seen: list[tuple[int, int, object]] = []
                real_preadv = os.preadv

                def spy(fd, iovs, off):
                    seen.append((off, len(iovs), iovs[0]))
                    return real_preadv(fd, iovs, off)

                with mock.patch("os.preadv", spy):
                    reader.read_into(reqs)

                seen.sort(key=lambda t: t[0])
                # the two large ranges alone and zero-copy, the four small
                # ones merged into one read
                self.assertEqual([(off, n_iov) for off, n_iov, _ in seen],
                                 [(0, 1), (big, 1), (2 * big + 4096, 1)])
                self.assertIs(seen[0][2], views[0])
                self.assertIs(seen[1][2], views[1])
                for (off, n), b in zip(ranges, bufs):
                    self.assertEqual(bytes(b), data[off:off + n])
            finally:
                reader.close()
        finally:
            os.unlink(path)

    def test_fill_coalesces_syscalls(self):
        ck = toy.Checkpoint()
        try:
            _, pools = ck.streaming(8)
            reader = next(iter(pools.values())).reader
            r0 = reader.reads
            every = sum(p.n_experts * p.expert_bytes for p in pools.values())
            iov_counts: list[int] = []
            real_preadv = os.preadv

            def spy(fd, iovs, off):
                iov_counts.append(len(iovs))
                return real_preadv(fd, iovs, off)

            with mock.patch("os.preadv", spy):
                resize_pools(pools, every)
            uncoalesced = sum(p.n_experts * len(p.projs) * len(p.parts)
                              for p in pools.values())
            self.assertLess(reader.reads - r0, uncoalesced // 4)
            self.assertTrue(iov_counts)
            self.assertEqual(set(iov_counts), {1})
            # Ascending slot allocation merges every full tensor into 1 request
            for p in pools.values():
                self.assertEqual([p.id2slot[e] for e in range(p.n_experts)],
                                 list(range(p.n_experts)))
                self.assertEqual(
                    len(p.slot_requests(list(range(p.n_experts)))),
                    len(p.projs) * len(p.parts))
            self.assertEqual(toy.wrong_slots(ck.ref, pools), [])

            # Partial pool grown to hold all experts also merges remaining runs
            _, pools2 = ck.streaming(8)
            p2 = pools2[0]
            p2.ensure([2, 5])
            p2.resize(p2.n_experts)
            missing = [e for e in range(p2.n_experts) if e not in p2.id2slot]
            p2.fill()
            n_tensors = len(p2.projs) * len(p2.parts)
            self.assertLess(len(p2.slot_requests(missing)),
                            (len(missing) * n_tensors) // 4)
            self.assertEqual(toy.wrong_slots(ck.ref, {0: p2}), [])
        finally:
            ck.close()

    def test_fill_reads_under_the_keepalive(self):
        """A fill keeps the GPU busy while it reads (keepalive_wait): a GPU
        idle for seconds lets macOS unwire the model mid-load and compress
        it. STREAMLX_KEEPALIVE=0 reads without it."""
        import streamlx.pool as pool_mod
        ck = toy.Checkpoint()
        try:
            for on in (True, False):
                with self.subTest(keepalive=on):
                    _, pools = ck.streaming(8)
                    reader = next(iter(pools.values())).reader
                    every = sum(p.n_experts * p.expert_bytes
                                for p in pools.values())
                    with mock.patch.object(pool_mod, "KEEPALIVE", on), \
                            mock.patch.object(reader, "read_into",
                                              wraps=reader.read_into) as spy:
                        resize_pools(pools, every)
                    self.assertTrue(spy.call_args_list)
                    want = pool_mod.keepalive_wait if on else None
                    self.assertTrue(all(c.kwargs.get("wait") is want
                                        for c in spy.call_args_list))
                    self.assertEqual(toy.wrong_slots(ck.ref, pools), [])
        finally:
            ck.close()

    def test_contiguous_runs_merge_destination_views(self):
        ck = toy.Checkpoint()
        try:
            _, pools = ck.streaming(8)
            pool = pools[0]
            n_tensors = len(pool.projs) * len(pool.parts)

            # One contiguous run [0..5] -> one merged request per tensor
            slab = pool.alloc_slab(6)
            reqs = pool.slab_requests(list(range(6)), slab)
            self.assertEqual(len(reqs), n_tensors)
            for (_, _, nb, buf), (proj, part) in zip(
                    reqs, [(p, pt) for p in pool.projs for pt in pool.parts]):
                want = 6 * pool.triples_loc[proj][part].row_stride
                self.assertEqual(nb, want)
                self.assertEqual(len(buf), want)

            # Two contiguous runs [0, 1, 2] and [5, 6] -> two requests per tensor
            slab2 = pool.alloc_slab(5)
            reqs2 = pool.slab_requests([0, 1, 2, 5, 6], slab2)
            self.assertEqual(len(reqs2), 2 * n_tensors)

            # Verify preadv receives single-buffer views when reading [0..5]
            # and loaded bytes match the reference weights bit-for-bit
            iov_counts = []
            real_preadv = os.preadv

            def spy(fd, iovs, off):
                iov_counts.append(len(iovs))
                return real_preadv(fd, iovs, off)

            with mock.patch("os.preadv", spy):
                pool.reader.read_into(reqs)
            self.assertTrue(iov_counts)
            # Each merged tensor view is 1 buffer (adjacent tensors in a shard
            # may still coalesce into one syscall, never one buffer per row)
            self.assertLessEqual(sum(iov_counts), n_tensors)

            ref_sw = ck.ref.model.layers[pool.layer].mlp.switch_mlp
            for proj in pool.projs:
                ref_p = getattr(ref_sw, proj)
                for part in pool.parts:
                    self.assertTrue(mx.array_equal(
                        slab[proj][part], getattr(ref_p, part)[:6]))

            # Oversized contiguous runs split at reader.max_span
            w_stride = pool.triples_loc[pool.projs[0]]["weight"].row_stride
            old_max = pool.reader.max_span
            pool.reader.max_span = 2 * w_stride
            try:
                split_reqs = pool.slab_requests(list(range(6)), slab)
                # 6 rows split into 3 chunks of 2 for each weight tensor
                w_reqs = [r for r in split_reqs if r[2] == 2 * w_stride]
                self.assertGreaterEqual(len(w_reqs), 3 * len(pool.projs))
            finally:
                pool.reader.max_span = old_max
        finally:
            ck.close()


class ExpertSweep(unittest.TestCase):
    """Prefill sweep through direct-from-pool resident batches and contiguous
    mini-slabs: bitwise identical to stock across cold, partial, and full
    pools, under both per-row and sorted gather kernels."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_cold_partial_full_bit_exact(self):
        # 16 tokens: per-row kernel (64 < 4*32); 64 tokens: sorted kernel (256 >= 4*32)
        for length in (16, 64):
            prompt = toy.prompt(length)
            want = self.ck.ref(mx.array([prompt]),
                               cache=make_prompt_cache(self.ck.ref))
            mx.eval(want)
            for slots, prefill_ids in ((8, []), (12, [0, 3, 7]),
                                       (12, list(range(12)))):
                with self.subTest(length=length, slots=slots,
                                  pre=len(prefill_ids)):
                    m, pools = self.ck.streaming(slots)
                    if prefill_ids:
                        for p in pools.values():
                            p.ensure(prefill_ids)
                    got = m(mx.array([prompt]), cache=make_prompt_cache(m))
                    mx.eval(got)
                    self.assertTrue(mx.array_equal(got, want))
                    self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
                    self.assertGreater(
                        sum(p.sweep_experts for p in pools.values()), 0)
                    if prefill_ids:
                        self.assertGreater(
                            sum(p.sweep_resident for p in pools.values()), 0)

    def test_recycled_slabs_and_sparse_sorted_resident_bit_exact(self):
        """Bit-exact vs stock when both new sweep paths fire: recycled
        mini-slabs read straight into MLX storage, and sparse resident gather
        under the sorted gather kernel."""
        prompt = toy.prompt(64)
        want = self.ck.ref(mx.array([prompt]),
                           cache=make_prompt_cache(self.ck.ref))
        mx.eval(want)

        m, pools = self.ck.streaming(24)
        for p in pools.values():
            p.ensure([0, 1, 2, 3])

        recycled = 0
        sparse_rows: list[int] = []
        orig_read = {}
        orig_view = {}
        for l, p in pools.items():
            m.model.layers[l].mlp.switch_mlp.sweep_batch = 2
            slab_ids: set[int] = set()
            r0, v0 = p.read_slab, p.view_slab
            orig_read[l], orig_view[l] = r0, v0

            def wrap_read(r0=r0, slab_ids=slab_ids):
                def _read(ids, slab=None):
                    nonlocal recycled
                    if slab is not None:
                        recycled += 1
                    res = r0(ids, slab)
                    slab_ids.add(id(res))
                    return res
                return _read

            def wrap_view(p=p, v0=v0, slab_ids=slab_ids):
                def _view(slab):
                    if slab is not p.pool and id(slab) not in slab_ids:
                        sparse_rows.append(
                            next(iter(slab.values()))["weight"].shape[0])
                    return v0(slab)
                return _view

            p.read_slab = wrap_read()
            p.view_slab = wrap_view()

        try:
            got = m(mx.array([prompt]), cache=make_prompt_cache(m))
            mx.eval(got)
        finally:
            for l, p in pools.items():
                p.read_slab = orig_read[l]
                p.view_slab = orig_view[l]

        self.assertTrue(mx.array_equal(got, want))
        self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
        self.assertGreater(recycled, 0)
        self.assertGreaterEqual(len(sparse_rows), 2)
        self.assertTrue(any(r >= 2 for r in sparse_rows))

    def test_slabs_released_before_next_layer_readahead(self):
        import gc
        import weakref
        import numpy as np
        from streamlx.integrate import _submit_slab

        class _TrackedSlab(dict):
            pass

        m, pools = self.ck.streaming(4)
        l0 = m.model.layers[0].mlp.switch_mlp
        l1 = m.model.layers[1].mlp.switch_mlp
        l0._next = l1
        l0.sweep_batch = 2
        l1.sweep_batch = 2

        orig_read0 = l0.pool.read_slab
        orig_read1 = l1.pool.read_slab
        l0_refs: list[weakref.ref] = []
        early_fut_refs: list[weakref.ref] = []
        live_during_next: list[tuple[int, int]] = []

        def track0(ids, slab=None):
            res = orig_read0(ids, slab)
            if slab is None:
                res = _TrackedSlab(res)
                l0_refs.append(weakref.ref(res))
            return res

        def track1(ids, slab=None):
            # Snapshot alive early futures and l0 slabs as l1 read-ahead runs
            live_during_next.append((
                sum(r() is not None for r in early_fut_refs),
                sum(r() is not None for r in l0_refs),
            ))
            return orig_read1(ids, slab)

        # Pre-populate 3 completed early batches on l0 (ids 0..5)
        l0._early = [([i, i + 1], _submit_slab(l0.pool, [i, i + 1],
                                               _TrackedSlab(l0.pool.alloc_slab(2))))
                     for i in (0, 2, 4)]
        for _, f in l0._early:
            early_fut_refs.append(weakref.ref(f))
            l0_refs.append(weakref.ref(f.result()))
        del f

        # Route all 32 experts on l0 so it has early + many own batches and
        # triggers next-layer read-ahead onto l1
        idx = np.arange(32, dtype=np.int32).reshape(1, 8, 4)
        x = mx.ones((1, 8, l0.pool.triples_loc["down_proj"]["weight"].shape[1]),
                    dtype=mx.bfloat16)
        mx.eval(x)

        was_gc = gc.isenabled()
        gc.disable()
        l0.pool.read_slab = track0
        l1.pool.read_slab = track1
        try:
            with mock.patch("streamlx.integrate._NEXT_BYTES",
                            4 * l0.pool.expert_bytes):
                y = l0._expert_sweep(x, idx)
                mx.eval(y)
            # Let the first read-ahead batch run, cancel the rest, drain workers
            if l1._early:
                l1._early[0][1].result()
            for _, f in (l1._early or [])[1:]:
                f.cancel()
            for _, f in (l1._early or [])[1:]:
                if not f.cancelled():
                    f.result()
            l1._early = None

            self.assertTrue(live_during_next, "next-layer read-ahead did not run")
            # All consumed early futures are dropped before l1 read-ahead runs,
            # and l0's live slabs stay bounded (<= 2 inflight + 1 current + 1 own)
            self.assertEqual(max(ef for ef, _ in live_during_next), 0)
            self.assertLessEqual(max(tot for _, tot in live_during_next), 4)
            self.assertEqual(sum(r() is not None for r in l0_refs), 0)
        finally:
            l0.pool.read_slab = orig_read0
            l1.pool.read_slab = orig_read1
            if was_gc:
                gc.enable()

    def test_sweep_batch_capped_by_bytes(self):
        import numpy as np

        m, pools = self.ck.streaming(4)
        eb = pools[0].expert_bytes

        # 3 experts fit in the byte cap -> sweep_batch == 3 (both layers)
        with mock.patch("streamlx.integrate._SWEEP_BATCH_BYTES", 3 * eb):
            sw0 = StreamingSwitchGLU(pools[0])
            sw1 = StreamingSwitchGLU(pools[1])
            self.assertEqual(sw0.sweep_batch, 3)
            self.assertEqual(sw1.sweep_batch, 3)

            sw0._next = sw1
            seen0: list[int] = []
            seen1: list[int] = []
            orig0, orig1 = pools[0].read_slab, pools[1].read_slab

            def spy0(ids, slab=None):
                seen0.append(len(ids))
                return orig0(ids, slab)

            def spy1(ids, slab=None):
                seen1.append(len(ids))
                return orig1(ids, slab)

            pools[0].read_slab = spy0
            pools[1].read_slab = spy1
            try:
                idx = np.arange(32, dtype=np.int32).reshape(1, 8, 4)
                x = mx.ones((1, 8, pools[0].triples_loc["down_proj"]["weight"].shape[1]),
                            dtype=mx.bfloat16)
                mx.eval(x)
                y = sw0._expert_sweep(x, idx)
                mx.eval(y)
                early_lens = [len(ids) for ids, _ in (sw1._early or [])]
                for _, f in (sw1._early or []):
                    f.cancel()
                for _, f in (sw1._early or []):
                    if not f.cancelled():
                        f.result()
                sw1._early = None
            finally:
                pools[0].read_slab = orig0
                pools[1].read_slab = orig1

            self.assertTrue(seen0)
            self.assertLessEqual(max(seen0), 3)
            self.assertTrue(early_lens)
            self.assertLessEqual(max(early_lens), 3)
            if seen1:
                self.assertLessEqual(max(seen1), 3)

        # Single expert larger than byte cap -> clamps cleanly to 1
        with mock.patch("streamlx.integrate._SWEEP_BATCH_BYTES", eb // 2):
            self.assertEqual(StreamingSwitchGLU(pools[0]).sweep_batch, 1)


if __name__ == "__main__":
    unittest.main()
