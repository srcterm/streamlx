"""Memory planning with a synthetic expert pool and measured MLX peaks."""
import argparse
import types
import unittest
from unittest import mock

from streamlx import serve

G = 2**30
M = 2**20


def pools():
    return {0: types.SimpleNamespace(n_slots=1, min_slots=1, n_experts=32,
                                     expert_bytes=G, _sliced=False)}


class BufferCache(unittest.TestCase):
    def test_flag(self):
        parse = serve._mlx_cache_bytes
        self.assertIsNone(parse("auto"))
        self.assertEqual(parse("0"), 0)
        self.assertEqual(parse("0.5"), G // 2)
        self.assertEqual(parse("3"), 3 * G)
        for arg in ("-1", "inf", "nan", "wrong"):
            with self.subTest(arg=arg), self.assertRaises(argparse.ArgumentTypeError):
                parse(arg)

    def test_largest_cap_with_fewest_passes(self):
        gov = serve.MemoryGovernor(memory_bytes=12 * G, margin=0,
                                   mlx_cache_bytes=None)
        gov.rest = 3 * G
        # After the minimum slots, 8 GiB remain. At 4 MiB/token the four
        # caps allow 1536, 1664, 1792 and 1920 history tokens respectively.
        for n, cap in ((0, 2), (1536, 2), (1537, 1.5), (1665, 1),
                       (1793, 0.5), (1921, 2), (3300, 1.5), (7500, 0.5)):
            with self.subTest(history=n):
                target = gov._cache_target(pools(), 0, n + 2, n, 4096)
                self.assertEqual(target, cap * G)
        self.assertEqual(gov._cache_target({}, 0, 1702, 1700, 4096), 2 * G)
        # A step limit can prevent any reduction, even for a long history.
        self.assertEqual(gov._cache_target(pools(), 0, 1702, 1700, 512), 2 * G)

    def test_measured_cost_and_kv_growth(self):
        gov = serve.MemoryGovernor(memory_bytes=12 * G, margin=0,
                                   mlx_cache_bytes=None)
        gov.rest, gov.pre, gov.slope = 3 * G, 2 * M, M // 4
        # 3000 tokens fit at 2 GiB until the KV projection takes 1 GiB.
        self.assertEqual(gov._cache_target(pools(), 0, 0, 3000, 4096), 2 * G)
        self.assertEqual(gov._cache_target(pools(), 0, 4096, 3000, 4096), G)
        self.assertEqual(gov._cache_target(pools(), G, 0, 3000, 4096), G)

    def test_pools_that_hold_every_expert(self):
        # 1,700 tokens are two chunks at 2 GiB and one at 1 GiB. The two
        # leave 3.7 GiB of pools: with 3.5 GiB of experts they read nothing,
        # while the one chunk would shrink the pools to 1.4 GiB and read the
        # rest. With 4 GiB of experts the two still read less.
        gov = serve.MemoryGovernor(memory_bytes=12 * G, margin=0,
                                   mlx_cache_bytes=None)
        gov.rest = 3 * G
        for n_experts, cap in ((7, 2), (8, 2), (64, 1)):
            with self.subTest(experts=n_experts):
                p = {0: types.SimpleNamespace(
                    n_slots=n_experts, min_slots=2, n_experts=n_experts,
                    expert_bytes=G // 2, _sliced=False)}
                self.assertEqual(gov._cache_target(p, 0, 1702, 1700, 4096),
                                 cap * G)

    @mock.patch.object(serve, "attention")
    @mock.patch.object(serve, "mx")
    def test_cap_that_fits(self, mx, attention):
        # With 2.5 GiB beside decoding's share and pools of at least 1 GiB,
        # 2 GiB would hold the pools under their floor for any history
        # (the peak past the limit), 1.5 GiB leaves them exactly that.
        mx.get_active_memory.return_value = 4.5 * G
        attention.peak_memory.return_value = 4.5 * G
        for limit, cut, cap in ((6, 1371, 1.5), (6, 100, 1.5),
                                (5, 1371, 0.5), (4.5, 1371, 0.5)):
            with self.subTest(limit=limit, history=cut):
                gov = serve.MemoryGovernor(memory_bytes=limit * G, margin=0,
                                           mlx_cache_bytes=None)
                gov.F = 3.5 * G
                with mock.patch.object(gov, "fit_pools"):
                    gov.on_request(pools(), dict(prompt=[1] * (cut + 2),
                                                 max_tokens=0), cut)
                self.assertEqual(gov.mlx_cache_bytes, cap * G)

    @mock.patch.object(serve, "attention")
    @mock.patch.object(serve, "mx")
    def test_once_per_request(self, mx, attention):
        gov = serve.MemoryGovernor(memory_bytes=12 * G, margin=0,
                                   mlx_cache_bytes=None)
        gov.F = 3 * G
        mx.get_active_memory.return_value = 4 * G
        attention.peak_memory.return_value = 4 * G
        p = pools()
        with mock.patch.object(gov, "fit_pools") as fit:
            for n, sizes in ((1700, [1700]), (1700, [1700]), (1800, [1800]),
                             (2000, [1000, 1000]), (1600, [1600]), (0, [])):
                gov.on_request(p, dict(prompt=[1] * (n + 2), max_tokens=6), n)
                self.assertEqual(gov.plan, sizes)
                work = sizes[0] * 4 * M if sizes else 0
                self.assertEqual(fit.call_args.args[1],
                                 9 * G - work - gov.mlx_cache_bytes)
        self.assertEqual(mx.set_cache_limit.call_args_list,
                         [mock.call(G), mock.call(G // 2), mock.call(2 * G),
                          mock.call(3 * G // 2), mock.call(2 * G)])
        self.assertEqual(mx.clear_cache.call_count, 3)  # only on shrink

    @mock.patch.object(serve, "attention")
    @mock.patch.object(serve, "mx")
    def test_fixed_and_unlimited(self, mx, attention):
        mx.get_active_memory.return_value = 3 * G
        attention.peak_memory.return_value = 3 * G
        for limit, opts, expected in ((9, {}, 2 * G),
                                      (9, dict(mlx_cache_bytes=0), 0),
                                      (0, dict(mlx_cache_bytes=None), 2 * G)):
            gov = serve.MemoryGovernor(memory_bytes=limit * G, **opts)
            with mock.patch.object(gov, "fit_pools"):
                gov.on_request(pools(), dict(prompt=[1]), 0)
            self.assertEqual(gov.mlx_cache_bytes, expected)
        mx.set_cache_limit.assert_not_called()
        mx.clear_cache.assert_not_called()


class ShortPrefill(unittest.TestCase):
    def setUp(self):
        self.p = pools()
        self.gov = serve.MemoryGovernor(memory_bytes=6 * G, margin=0,
                                       mlx_cache_bytes=None)
        self.gov.mlx_cache_bytes = G // 2
        self.gov.rest = self.gov.F = self.gov.base = 3.5 * G
        self.gov.fit_pools = mock.Mock()
        self.attention = self.enterContext(mock.patch.object(serve, "attention"))

    def run_first(self, plan, step=4096, held=M):
        n = plan[0]
        self.attention.peak_memory.return_value = self.gov.base + G + n * held
        return self.gov.on_chunk(self.p, [], n, n, plan[1:], sum(plan[1:]), step)

    def test_learn_from_even_split(self):
        plan = self.gov.plan_chunks(self.p, 1371, 1376, 0, 4096)
        self.assertEqual(plan, [229, 229, 229, 228, 228, 228])
        self.assertEqual(self.run_first(plan), [571, 571])
        self.assertEqual(self.gov.pre, M)
        self.assertEqual(self.gov.fit_pools.call_args.args[1], 2 * G - 571 * M)

    def test_ignore_unrepresentative_samples(self):
        self.run_first([100])
        self.run_first([128, 128], step=128)
        self.run_first([229, 229], held=0)
        self.assertIsNone(self.gov.pre)

    def test_fixed_cache_keeps_original_split(self):
        self.gov.auto_cache = False
        plan = self.gov.plan_chunks(self.p, 1371, 1376, 0, 4096)
        self.assertEqual(self.run_first(plan), plan[1:])
        self.assertIsNone(self.gov.pre)

    def test_no_zero_rate(self):
        # A long chunk that held nothing above decoding's share must not
        # leave a rate of 0, with either cap: the pools would then take the
        # memory the next chunk needs.
        for auto in (True, False):
            with self.subTest(auto=auto):
                self.gov.auto_cache, self.gov.pre = auto, None
                self.run_first([300, 300], held=0)
                self.run_first([300, 300], held=-M)
                self.assertIsNone(self.gov.pre)
                self.run_first([300, 300])
                self.assertEqual(self.gov.pre, M)

    def test_rate_above_what_was_resident(self):
        # Decoding's share F is 1 GiB above what was resident: decoding's
        # own buffers. Taken above F, 229 tokens at 4.5 MiB would give
        # 0.03 MiB a token, and the other 529 one chunk with pools that
        # leave it 15 MiB.
        self.gov.base, self.gov.rest = 2 * G, 3 * G
        self.gov.F = self.gov.rest
        self.assertEqual(self.run_first([229, 229, 300], held=4.5 * M),
                         [265, 264])
        self.assertEqual(self.gov.pre, 4.5 * M)
        self.assertEqual(self.gov.fit_pools.call_args.args[1],
                         2.5 * G - 265 * 4.5 * M)
