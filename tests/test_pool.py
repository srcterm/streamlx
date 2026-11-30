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
    scatter-gather preadv calls without corrupting destination buffers."""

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

    def test_fill_coalesces_syscalls(self):
        ck = toy.Checkpoint()
        try:
            _, pools = ck.streaming(8)
            reader = next(iter(pools.values())).reader
            r0 = reader.reads
            every = sum(p.n_experts * p.expert_bytes for p in pools.values())
            resize_pools(pools, every)
            uncoalesced = sum(p.n_experts * len(p.projs) * len(p.parts)
                              for p in pools.values())
            self.assertLess(reader.reads - r0, uncoalesced // 4)
            self.assertEqual(toy.wrong_slots(ck.ref, pools), [])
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


if __name__ == "__main__":
    unittest.main()
