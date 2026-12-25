"""The pipelined decoder on the toy checkpoint: every stream's logits must
be the stock model's, bit for bit, whatever the number of streams, the pool
size, the cache kind and the drafts that turn out wrong."""
import importlib.util
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache

import toy
from streamlx import pipeline
from streamlx import pool as pool_mod
from streamlx.integrate import prefill_cache, resize_pools
from streamlx.pipeline import PipelinedDecoder
from streamlx.pipeline_adapters import adapter_for

N, PROMPT = 48, toy.prompt()


def _other(rng, t: int, vocab: int) -> int:
    """A token that is not t: a wrong draft."""
    return (t + 1 + int(rng.integers(0, vocab - 1))) % vocab


def _drafts(rng, seq, i: int, n: int, most: int, wrong: float,
            vocab: int = toy.VOCAB):
    """A step's tokens from seq[i], up to `most` and none past seq[n - 1],
    each draft wrong with probability `wrong`; and how many are kept."""
    toks, a = [seq[i]], None
    for j in range(1, min(int(rng.integers(1, most + 1)), n - i)):
        t = seq[i + j]
        if rng.random() < wrong:
            t = _other(rng, t, vocab)
            a = j if a is None else a
        toks.append(t)
    return toks, len(toks) if a is None else a


class Scheduler(unittest.TestCase):
    """Steps of K accepted tokens: the logits, and what a step leaves in
    the pools (the LRU order the tokens would have left one after another)."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()
        cls.seq, cls.want = toy.greedy(cls.ck.ref, PROMPT, N)

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def run_steps(self, slots, K):
        m, pools = self.ck.streaming(slots)
        ad = adapter_for(m, None)
        cache = make_prompt_cache(m)
        mx.eval(m(mx.array([PROMPT]), cache=cache))
        dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=K,
                               adaptive=False, self_gate=False)
        ref = {l: OrderedDict.fromkeys(p.id2slot) for l, p in pools.items()}
        settle, bad_pools = PipelinedDecoder._settle, []

        def checked(self_, s):
            done = list(s.done)
            used = {l: [list(u) for u in self_._used.get(l, ())] for l in done}
            settle(self_, s)
            for l in done:
                pool, lru = self_.pools[l], ref[l]
                for uniq in used[l]:
                    for e in uniq:
                        if e in lru:
                            lru.move_to_end(e)
                        else:
                            if len(lru) >= pool.n_slots:
                                lru.popitem(last=False)
                            lru[e] = True
                if list(pool.id2slot) != list(lru):
                    bad_pools.append(l)

        same = 0
        # (the order checked is LRU's: pools that rank keep another)
        with mock.patch.object(PipelinedDecoder, "_settle", checked), \
                mock.patch.object(pool_mod, "RANK_EVICT", "lru"):
            for i in range(0, N, K):
                outs, hid, _ = dec.step(self.seq[i:i + K], len(PROMPT) + i)
                for j, (o, h) in enumerate(zip(outs, hid)):
                    same += (bool(mx.array_equal(ad.logits(h)[0, -1],
                                                 self.want[i + j]))
                             and o == self.seq[i + j + 1])
        return same, bad_pools, toy.wrong_slots(self.ck.ref, pools)

    def test_logits_and_pools(self):
        # 32 slots hold every expert; 4 are the routed top-k, so most of a
        # step's experts find no slot and are read as arrays
        for slots in (32, 16, 8, 4):
            for K in (1, 2, 3, 4):
                with self.subTest(slots=slots, K=K):
                    same, bad_pools, bad_slots = self.run_steps(slots, K)
                    self.assertEqual(same, N)
                    self.assertEqual(bad_pools, [])
                    self.assertEqual(bad_slots, [])


class Rollback(unittest.TestCase):
    """Wrong drafts rolled back, on a cache that appends (KVCache) and on
    windows written in place over rows they still read (RotatingKVCache)."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    @staticmethod
    def caches(model, window):
        if window is None:
            return [KVCache() for _ in model.layers]
        return [RotatingKVCache(max_size=window, keep=0) for _ in model.layers]

    def test_rejected_drafts(self):
        n = 64
        for window in (None, 4, 8, 32):       # the prompt is 12 tokens
            seq, want = toy.greedy(self.ck.ref, PROMPT, n,
                                   self.caches(self.ck.ref, window))
            for wrong in (0.0, 0.4):
                with self.subTest(window=window, wrong=wrong):
                    rng = np.random.default_rng(1)
                    m, pools = self.ck.streaming(8)
                    ad = adapter_for(m, None)
                    cache = self.caches(m, window)
                    mx.eval(m(mx.array([PROMPT]), cache=cache))
                    dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=4,
                                           adaptive=False, self_gate=False)
                    i = same = rolled = 0
                    while i < n:
                        toks, a = _drafts(rng, seq, i, n, 4, wrong)
                        outs, hid, snaps = dec.step(toks, len(PROMPT) + i)
                        for j in range(a):
                            same += (bool(mx.array_equal(
                                ad.logits(hid[j])[0, -1], want[i + j]))
                                and outs[j] == seq[i + j + 1])
                        dec.rollback(snaps, a)
                        rolled += len(toks) - a
                        i += a
                    self.assertEqual(same, n)
                    self.assertEqual(rolled > 0, wrong > 0)

    def test_stream0_snapshot_contract(self):
        # Public step() + rollback(snaps, 0) restores every layer to before
        # stream 0 (both multi-token and single-token) and reproduces
        # reference next-token logits bit-for-bit.
        m, pools = self.ck.streaming(8)
        ad = adapter_for(m, None)
        cache = self.caches(m, None)
        ref_cache = self.caches(self.ck.ref, None)
        mx.eval(m(mx.array([PROMPT]), cache=cache),
                self.ck.ref(mx.array([PROMPT]), cache=ref_cache))
        dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=3,
                               adaptive=False, self_gate=False)
        for step_toks in ([1, 2, 3], [9]):
            _, _, snaps = dec.step(step_toks, len(PROMPT))
            self.assertTrue(all(ls[0] is not None for ls in snaps))
            dec.rollback(snaps, 0)
            self.assertEqual(cache[0].offset, len(PROMPT))
        got = m(mx.array([[7]]), cache=cache)
        want = self.ck.ref(mx.array([[7]]), cache=ref_cache)
        mx.eval(got, want)
        self.assertTrue(bool(mx.array_equal(got, want)))

        # Built-in generate() skips stream-0 snapshots internally (always
        # keeps stream 0) while restoring _snap0=True afterwards.
        seq, _ = toy.greedy(self.ck.ref, PROMPT, 12)
        m2, pools2 = self.ck.streaming(8)
        ad2 = adapter_for(m2, _Head(seq, _Clock()))
        cache2 = self.caches(m2, None)
        logits, rows = ad2.forward_taps(mx.array([PROMPT]), cache2)
        mx.eval(logits, rows)
        dec2 = PipelinedDecoder(ad2, pools2, ad2.views(cache2), k_max=3,
                                adaptive=False, self_gate=False, lookup=0)
        seen_snaps = []
        orig_step = dec2.step

        def spy_step(toks, off):
            outs, hids, sn = orig_step(toks, off)
            seen_snaps.append(sn)
            return outs, hids, sn

        dec2.step = spy_step
        out = dec2.generate(seq[0], rows[:, -1:], len(PROMPT), 12)
        self.assertEqual(out, seq[:12])
        self.assertTrue(seen_snaps)
        for sn in seen_snaps:
            self.assertTrue(all(ls[0] is None and ls[1] is not None
                                for ls in sn))
        self.assertTrue(dec2._snap0)

    def test_verify_skips_trimmable_snapshot_and_handles_wrap(self):
        from mlx_lm.models.cache import BatchRotatingKVCache

        m, _ = self.ck.held()
        ad = adapter_for(m, None)
        # Pure KVCache: stays trimmable -> verify takes no snapshot
        kv = self.caches(m, None)
        mx.eval(m(mx.array([PROMPT]), cache=kv))
        _, _, rec = ad.verify([1, 2, 3], kv)
        self.assertIsNone(rec.snap)
        ad.rollback(kv, rec, 1)
        self.assertEqual(kv[0].offset, len(PROMPT) + 1)

        # RotatingKVCache about to wrap on this verify step -> must snapshot
        rot = self.caches(m, len(PROMPT) + 2)
        mx.eval(m(mx.array([PROMPT]), cache=rot))
        self.assertTrue(rot[0].is_trimmable())
        _, _, rec = ad.verify([1, 2, 3], rot)
        self.assertIsNotNone(rec.snap)
        ad.rollback(rot, rec, 1)
        self.assertEqual(rot[0].offset, len(PROMPT) + 1)

        # Padded BatchRotatingKVCache: max_size=8, left_padding=4, 6 occupied
        # positions -> logical offset=2, physical _offset=6; 3-token verify
        # crosses window 8 -> must snapshot so rollback does not crash
        brot = [BatchRotatingKVCache(max_size=8, left_padding=[4])
                for _ in m.layers]
        mx.eval(m(mx.array([PROMPT[:6]]), cache=brot))
        self.assertEqual(int(brot[0].offset.item()), 2)
        self.assertEqual(brot[0]._offset, 6)
        self.assertTrue(brot[0].is_trimmable())
        _, _, rec = ad.verify([1, 2, 3], brot)
        self.assertIsNotNone(rec.snap)
        ad.rollback(brot, rec, 1)
        self.assertEqual(brot[0]._offset, 7)
        self.assertEqual(int(brot[0].offset.item()), 3)

        # Unfamiliar cache class conservatively retains snapshot
        class _CustomTrimmable:
            def is_trimmable(self):
                return True

        self.assertFalse(ad._stays_trimmable([_CustomTrimmable()], 1))


class OneForward(unittest.TestCase):
    """A model whose experts are all in memory checks a step's drafts in one
    forward of its tokens (the adapter's verify): the tokens are the stock
    model's, and rejected drafts leave the caches as the tokens kept would
    have: trimmed (KVCache, a window not yet full) or put back and run again
    (a window that has wrapped)."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_rejected_drafts(self):
        ck, n = self.ck, 64
        for window in (None, 4, 32):          # the prompt is 12 tokens
            seq, _ = toy.greedy(ck.ref, PROMPT, n,
                                Rollback.caches(ck.ref, window))
            with self.subTest(window=window):
                rng = np.random.default_rng(1)
                m, pools = ck.held()
                ad = adapter_for(m, None)
                cache = Rollback.caches(m, window)
                mx.eval(m(mx.array([PROMPT]), cache=cache))
                dec = PipelinedDecoder(ad, pools, ad.views(cache),
                                       adaptive=False, self_gate=False)
                self.assertTrue(dec.one_forward)
                i = same = rolled = 0
                while i < n:
                    toks, a = _drafts(rng, seq, i, n, 6, 0.3)
                    outs, _hid, rec = dec.step(toks, len(PROMPT) + i)
                    same += sum(outs[j] == seq[i + j + 1] for j in range(a))
                    dec.rollback(rec, a)
                    self.assertEqual(ad.offset(cache), len(PROMPT) + i + a)
                    rolled += len(toks) - a
                    i += a
                self.assertEqual(same, n)
                self.assertGreater(rolled, 0)

    def test_a_new_kind_of_step(self):
        # pools resized between requests (--memory-gib) so that the steps go
        # from one forward to streams: the self-gate's and the K controller's
        # times, of one-forward steps, are dropped
        m, pools = self.ck.held()
        ad = adapter_for(m, SimpleNamespace(tap_layers=(3,)))
        dec = PipelinedDecoder(ad, pools, [], k_max=4, plain_fn=ad.plain)
        self.assertTrue(dec.one_forward and dec.self_gate)
        dec.gate.spt, dec.k_ctrl.t_step = {"on": 0.02, "off": 0.03}, {4: 0.1}
        dec._mode()                                   # the same kind: kept
        self.assertEqual(dec.gate.spt["on"], 0.02)
        resize_pools(pools, sum(8 * p.expert_bytes for p in pools.values()))
        dec._mode()
        self.assertFalse(dec.one_forward)
        self.assertEqual((dec.gate.spt, dec.k_ctrl.t_step),
                         ({"on": None, "off": None}, {}))

    def test_streams_where_experts_are_read(self):
        m, pools = self.ck.streaming(8)
        ad = adapter_for(m, None)
        dec = PipelinedDecoder(ad, pools, [], k_max=1)
        self.assertFalse(dec.one_forward)
        self.assertEqual(dec.k_copy, 4)       # no head: four streams a copy
        # and no head: a plain step is the model's forward, nothing recorded
        self.assertIsNone(ad.plain(PROMPT[0], make_prompt_cache(m))[1])

    def test_layers_the_adapter_does_not_split(self):
        # (a hybrid stack: no streams, so copies only in one forward, and
        # a draft head is refused)
        from streamlx import pipeline_adapters

        ck = self.ck
        seq, _ = toy.greedy(ck.ref, PROMPT, N)
        with mock.patch.object(pipeline_adapters, "_ATTN", ("no_such",)):
            for held in (False, True):
                m, pools = ck.held() if held else ck.streaming(8)
                ad = pipeline_adapters.headless_adapter(m, pools)
                self.assertIsNone(ad.begin)
                cache = make_prompt_cache(m)
                mx.eval(m(mx.array([PROMPT]), cache=cache))
                dec = PipelinedDecoder(ad, pools, cache, k_max=1,
                                       plain_fn=ad.plain)
                out = dec.generate(seq[0], None, len(PROMPT), N,
                                   context=PROMPT + seq)
                self.assertEqual(out, seq[:N])
                self.assertEqual((dec.one_forward, dec.lookup.kept > N // 3),
                                 (held, held))
            with self.assertRaises(AttributeError):
                adapter_for(m, SimpleNamespace(tap_layers=(3,)))


class _KeywordOnly(nn.Module):
    """An attention as mlx-lm's new cache API (#2135) has it: mask and cache
    keyword-only (`def __call__(self, x, *, mask=None, cache)`)."""

    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def __call__(self, x, *, mask=None, cache=None):
        return self.attn(x, mask=mask, cache=cache)


@contextmanager
def _keyword_only_attention(ad):
    """The adapter's layers with keyword-only attentions while it runs."""
    kept = [getattr(layer, ad._attn) for layer in ad.layers]
    for layer, attn in zip(ad.layers, kept):
        setattr(layer, ad._attn, _KeywordOnly(attn))
    try:
        yield
    finally:
        for layer, attn in zip(ad.layers, kept):
            setattr(layer, ad._attn, attn)


class LayerShapes(unittest.TestCase):
    """With no draft head, copies stream through the standard adapter's
    split only where it computes what the model's own forward does
    (pipeline_adapters._SPLIT): checked on a tiny random model of each such
    mlx-lm type, the split passing each attention its mask and cache as
    keywords, as mlx-lm #2135's keyword-only layers need. Any other gets
    WholeModelAdapter, the model's own forward: copies in one forward while
    every expert is held, plain steps while they stream (HunYuan's attention
    also returns its keys and values, for the next layer). A model the
    loader holds whole gets no decoder."""

    def test_split_is_the_forward(self):
        from streamlx.pipeline_adapters import (_SPLIT, StandardMoEAdapter,
                                                WholeModelAdapter)

        self.assertLessEqual(_SPLIT, set(toy.SHAPES))    # each checked here
        for mt, args in sorted(toy.SHAPES.items()):
            with self.subTest(model_type=mt):
                if importlib.util.find_spec(f"mlx_lm.models.{mt}") is None:
                    self.skipTest(f"no {mt} in this mlx-lm")
                mx.random.seed(0)
                m = toy.build(args=args, quantize=False)
                ad = adapter_for(m)
                if mt not in _SPLIT:
                    self.assertIsInstance(ad, WholeModelAdapter)
                    continue
                self.assertIs(type(ad), StandardMoEAdapter)
                own, split = make_prompt_cache(m), make_prompt_cache(m)
                mx.eval(m(mx.array([PROMPT]), cache=split))
                tok = toy.pick(m(mx.array([PROMPT]), cache=own)[0, -1])
                for i in range(8):
                    want = m(mx.array([[tok]]), cache=own)[0, -1]
                    ids, h, pos = ad.prep(tok, len(PROMPT) + i)
                    ctx = ad.masks(h, split)
                    with _keyword_only_attention(ad):
                        for l in range(len(ad.layers)):
                            h = ad.finish(l, ad.begin(l, h, ids, ctx, split,
                                                      pos))
                    self.assertTrue(bool(mx.array_equal(ad.logits(h)[0, -1],
                                                        want)))
                    tok = toy.pick(want)

    def test_mistral5_hybrid_layers(self):
        """Exercise both mlx-lm layouts' masks, recurrence and expert layers."""
        from streamlx.mistral5 import Mistral5Text, ModelArgs

        model = Mistral5Text(ModelArgs(
            vocab_size=64, hidden_size=64, hybrid_layer_pattern="M*E",
            num_attention_heads=2, head_dim=32, index_head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=16,
            n_routed_experts=4, num_experts_per_tok=2,
            moe_intermediate_size=64, moe_latent_size=32))
        cache = make_prompt_cache(model)
        # 32 tokens x 2 experts reaches mlx-lm's sorted gather path.
        mx.eval(model(mx.arange(32)[None], cache=cache))
        logits = model(mx.array([[32]]), cache=cache)
        self.assertEqual(logits.shape, (1, 1, 64))
        self.assertTrue(bool(mx.all(mx.isfinite(logits))))

    def test_hunyuan(self):
        from streamlx.pipeline_adapters import (WholeModelAdapter,
                                                headless_adapter)

        if importlib.util.find_spec("mlx_lm.models.hunyuan") is None:
            self.skipTest("no hunyuan in this mlx-lm")
        ck = toy.Checkpoint(args=toy.SHAPES["hunyuan"])
        self.addCleanup(ck.close)
        seq, _ = toy.greedy(ck.ref, PROMPT, N)
        for held in (False, True):          # 8 of its 16 experts, then all
            with self.subTest(held=held):
                m, pools = ck.held() if held else ck.streaming(8)
                ad = headless_adapter(m, pools)
                self.assertIsInstance(ad, WholeModelAdapter)
                cache = make_prompt_cache(m)
                mx.eval(m(mx.array([PROMPT]), cache=cache))
                dec = PipelinedDecoder(ad, pools, cache, k_max=1,
                                       plain_fn=ad.plain)
                out = dec.generate(seq[0], None, len(PROMPT), N,
                                   context=PROMPT + seq)
                self.assertEqual(out, seq[:N])
                self.assertEqual((dec.one_forward, dec.lookup.kept > 0),
                                 (held, held))

    def test_a_model_held_whole(self):
        # (the loader streams no expert of it: mlx-lm's Mixtral keeps them in
        # block_sparse_moe) it decodes as mlx-lm's
        from streamlx.pipeline_adapters import headless_adapter

        self.assertIsNone(headless_adapter(toy.build(), {}))


class _Clock:
    """The pipeline's clock in the gate test: time passes only where the
    test spends it, so what the gate charged a step is exact on any machine
    (on a hosted runner, steps and sleeps vary by more than the terms)."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def spend(self, seconds):
        self.now += seconds


class _Head:
    """A draft head that proposes the stock model's own continuation, with
    a wrong token in every fourth draft, and takes DRAFT seconds of the
    clock to draft and FEED to be fed the tokens of a step while the gate
    has drafting off."""
    tap_layers = (3,)
    DRAFT, FEED = 0.5, 0.125

    def __init__(self, seq, clock):
        self.seq, self.clock, self.pos, self.calls = seq, clock, 0, 0

    def reset(self):
        self.pos = 0

    def prime_pairs(self, hidden, next_ids=None):    # the gate's feed
        self.pos += int(hidden.shape[1])
        self.clock.spend(self.FEED)

    def draft(self, pairs, depth):
        self.clock.spend(self.DRAFT)
        self.pos += len(pairs)
        self.calls += 1
        toks = list(self.seq[self.pos:self.pos + depth])
        if self.calls % 4 == 0 and toks:
            toks[-1] = (toks[-1] + 1) % toy.VOCAB
        return toks, [0.9] * len(toks)


class DecodeLoop(unittest.TestCase):
    """decode() with a draft head and the self-gate: the tokens, and what
    the gate charges each arm (its own time up to where its next step can
    begin: drafting = draft + step + rollback, plain = step + feed)."""
    STEP, ROLLBACK, PLAIN = 1.0, 0.25, 2.0     # seconds of the clock

    def test_tokens_and_gate(self):
        n = 160
        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        seq, _ = toy.greedy(ck.ref, PROMPT, n)
        m, pools = ck.streaming(8)
        clock = _Clock()
        head = _Head(seq, clock)
        ad = adapter_for(m, head)
        cache = make_prompt_cache(m)
        logits, rows = ad.forward_taps(mx.array([PROMPT]), cache)
        mx.eval(logits, rows)
        dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=3,
                               adaptive=False, plain_fn=ad.plain,
                               self_gate=True, lookup=0)   # the head's drafts
        dec.gate.probe, dec.gate.min_samples, dec.gate.hold = 8, 4, 16
        ran, charged = [], {"step": [], "plain": [], "undrafted": []}

        def spending(name, fn, seconds):
            def run(*a, **kw):
                clock.spend(seconds)
                if name != "rollback":
                    ran.append(name)
                return fn(*a, **kw)
            return run

        account = dec.gate.account

        def recording(dt, tokens):
            # a plain step with drafting on: the head had nothing to propose
            kind = ("undrafted" if ran[-1] == "plain" and dec.drafting
                    else ran[-1])
            charged[kind].append(dt + dec.gate.draft_s)
            account(dt, tokens)

        dec.plain_fn = spending("plain", dec.plain_fn, self.PLAIN)
        dec.step = spending("step", dec.step, self.STEP)
        dec.rollback = spending("rollback", dec.rollback, self.ROLLBACK)
        dec.gate.account = recording
        with mock.patch.object(pipeline, "time", clock):
            out = dec.generate(seq[0], rows[:, -1:], len(PROMPT), n)
        self.assertEqual(out, seq[:len(out)])
        self.assertGreater(dec.draft_tried, dec.draft_ok)    # some rejected
        self.assertEqual(toy.wrong_slots(ck.ref, pools), [])
        drafting = head.DRAFT + self.STEP + self.ROLLBACK
        plain = self.PLAIN + head.FEED
        self.assertGreater(len(charged["step"]), 8)
        self.assertGreater(len(charged["plain"]), 8)
        self.assertEqual(set(charged["step"]), {drafting})
        self.assertEqual(set(charged["plain"]), {plain})
        on, off = dec.gate.spt["on"], dec.gate.spt["off"]
        self.assertEqual(off, plain)                 # a token a plain step
        self.assertGreaterEqual(on, drafting / dec.k_max)
        self.assertLessEqual(on, drafting)
        self.assertTrue(dec.gate.decisions)


class _CountingHead(_Head):
    """_Head that checks, at each draft, that it has been given every
    committed token's pair (fed or with the draft) and no more."""

    def __init__(self, seq, clock, committed):
        super().__init__(seq, clock)
        self.committed, self.fed, self.drafts, self.late = committed, 0, [], []

    def prime_pairs(self, hidden, next_ids=None):
        self.fed += int(hidden.shape[1])
        super().prime_pairs(hidden, next_ids)

    def draft(self, pairs, depth):
        self.drafts.append(len(pairs))
        if self.pos + len(pairs) != self.committed():
            self.late.append((self.pos + len(pairs), self.committed()))
        return super().draft(pairs, depth)


class RunAhead(unittest.TestCase):
    """Every expert held: plain steps run one ahead, the next one queued on
    this one's argmax before it is read. The ids are plain decoding's; a
    reader that stops early leaves the cache just after the last id out; and
    while the gate has drafting off the head is fed nothing per token, its
    next draft getting every committed pair."""

    def setUp(self):
        self.ck = toy.Checkpoint()
        self.addCleanup(self.ck.close)
        self.seq, _ = toy.greedy(self.ck.ref, PROMPT, N)
        self.m, self.pools = self.ck.held()

    def _decoder(self, head, **kw):
        ad = adapter_for(self.m, head)
        cache = make_prompt_cache(self.m)
        logits, rows = ad.forward_taps(mx.array([PROMPT]), cache)
        mx.eval(logits, rows)
        dec = PipelinedDecoder(ad, self.pools, ad.views(cache),
                               plain_fn=ad.plain, **kw)
        return dec, cache, rows[:, -1:]

    def test_plain_ids_and_cache_end(self):
        dec, cache, row = self._decoder(_Head(self.seq, _Clock()), k_max=1,
                                        self_gate=False)
        fed = []
        plain = dec.plain_fn
        dec.plain_fn = lambda tok, c: (fed.append(tok), plain(tok, c))[1]
        out = dec.generate(self.seq[0], row, len(PROMPT), N)
        self.assertEqual(out, self.seq[:N])
        # every forward after the first went in on the step before's argmax
        self.assertIsInstance(fed[0], int)
        self.assertTrue(all(isinstance(t, mx.array) for t in fed[1:]))
        self.assertEqual(cache[0].offset, len(PROMPT) + N - 1)
        # a reader that stops after k ids: the forward of the k-th ran too
        dec, cache, row = self._decoder(_Head(self.seq, _Clock()), k_max=1,
                                        self_gate=False)
        it = dec.decode(self.seq[0], row, len(PROMPT), N)
        k = 5
        got = [next(it) for _ in range(k)]
        it.close()
        self.assertEqual(got, self.seq[1:k + 1])
        self.assertEqual(cache[0].offset, len(PROMPT) + k + 1)

    def test_not_where_the_forward_reads_the_token(self):
        """An adapter whose plain forward reads the token id on the host
        (plain_lazy False: DeepSeek-V4.1's and Qwen3.8's embedding rows)
        gets every step's token as an id, in turn."""
        dec, cache, row = self._decoder(_Head(self.seq, _Clock()), k_max=1,
                                        self_gate=False)
        dec.ad.plain_lazy = False
        fed = []
        plain = dec.plain_fn
        dec.plain_fn = lambda tok, c: (fed.append(tok), plain(tok, c))[1]
        out = dec.generate(self.seq[0], row, len(PROMPT), N)
        self.assertEqual(out, self.seq[:N])
        self.assertTrue(all(isinstance(t, int) for t in fed))
        self.assertEqual(cache[0].offset, len(PROMPT) + N - 1)

    def test_head_kept_while_gated_off(self):
        out = []
        head = _CountingHead(self.seq, _Clock(), lambda: len(out))
        dec, cache, row = self._decoder(head, k_max=3, adaptive=False,
                                        self_gate=True, lookup=0)
        dec.gate.probe, dec.gate.min_samples, dec.gate.hold = 8, 4, 16
        out.append(self.seq[0])
        got = dec.generate(self.seq[0], row, len(PROMPT), N,
                           on_token=out.append)
        self.assertEqual(got, self.seq[:N])
        self.assertEqual(head.late, [])      # never short of a pair
        self.assertEqual(head.fed, 0)        # nothing fed per token
        self.assertGreater(head.drafts[0], 8)    # the gated-off run's pairs
        self.assertGreater(dec.draft_ok, 0)


class _MuteHead(_Head):
    """A head with nothing to propose: every draft is a copy."""

    def draft(self, pairs, depth):
        self.pos += len(pairs)
        self.calls += 1
        return [], []


class CopiedDrafts(unittest.TestCase):
    """Drafts by copy (pipeline.Lookup): where the last three tokens occurred
    before, what followed them is the draft, once it has predicted a few
    tokens. With the continuation in the conversation already, streamed
    decoding takes it in steps of k_copy and gives plain decoding's tokens;
    where the copy is wrong the drafts are rolled back; and a copy is
    drafted from with no head at all and whatever the gate's arm, outside
    its accounts."""

    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()
        cls.seq, _ = toy.greedy(cls.ck.ref, PROMPT, N)

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_lookup(self):
        lk = pipeline.Lookup(3)
        lk.reset(range(1, 10))                    # 1 .. 9
        for t in (50, 2, 3, 4):
            lk.push(t)
        self.assertEqual((lk.run, lk.propose(2)), (0, [5, 6]))    # found
        lk.push(5)
        self.assertEqual((lk.run, lk.propose(4)), (1, [6, 7, 8, 9]))
        self.assertEqual(lk.propose(8), [6, 7, 8, 9, 50, 2, 3, 4])
        lk.push(6)
        lk.push(99)                               # the copy ends
        self.assertEqual((lk.run, lk.propose(4)), (0, []))
        for t in (3, 4, 5, 6):                    # the latest place wins
            lk.push(t)
        self.assertEqual(lk.propose(2), [99, 3])
        lk.reset(())
        for t in (1, 2, 3, 1, 2, 3, 1, 2):        # the reply repeats itself
            lk.push(t)
        self.assertEqual((lk.run, lk.propose(6)), (2, [3, 1, 2]))

    def test_lookup_incremental_reset_and_unpack(self):
        base = list(range(1, 20))
        lk = pipeline.Lookup(3)
        lk.reset(base)
        for t in (50, 51, 52):
            lk.push(t)
        at_id = id(lk.at)
        # Extending the exact previous sequence reuses self.at incrementally
        ext = base + [50, 51, 52, 60, 2, 3, 4, 70]
        lk.reset(ext)
        self.assertEqual(id(lk.at), at_id)
        fresh = pipeline.Lookup(3)
        fresh.reset(ext)
        self.assertEqual(lk.at, fresh.at)
        for t in (2, 3, 4):
            lk.push(t)
            fresh.push(t)
        self.assertEqual(lk.propose(4), fresh.propose(4))
        self.assertEqual(lk.propose(4), [70, 2, 3, 4])

        # Non-prefix reset rebuilds cleanly
        lk.reset([9, 8, 7, 6])
        self.assertNotEqual(id(lk.at), at_id)
        self.assertEqual(len(lk.at), 1)

        # Out-of-range token unpacks safely without breaking matches
        lk.reset([1, 2, 3, 4, 5])
        lk.push(1 << 25)
        self.assertFalse(lk._pack)
        for t in (1, 2, 3):
            lk.push(t)
        self.assertEqual(lk.propose(2), [4, 5])

        # Decoder close() is idempotent; closed step() and failed submit()
        # never leave claimed pool slots stuck as resident.
        m, pools = self.ck.streaming(8)
        ad = adapter_for(m, None)
        cache = make_prompt_cache(m)
        mx.eval(m(mx.array([PROMPT]), cache=cache))
        for p in pools.values():
            p.forget(list(p.id2slot))
        dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=2,
                               adaptive=False, self_gate=False)
        with mock.patch.object(dec.ex, "submit",
                               side_effect=RuntimeError("submit boom")):
            with self.assertRaises(RuntimeError):
                dec.step([1], len(PROMPT))
        self.assertTrue(all(not p.id2slot for p in pools.values()))
        dec.close()
        dec.close()
        self.assertIsNone(dec.ex)
        off0 = cache[0].offset
        with self.assertRaises(RuntimeError):
            dec.step([1], off0)
        self.assertEqual(cache[0].offset, off0)
        self.assertTrue(all(not p.id2slot for p in pools.values()))

        # All-held (one_forward) decoder also rejects step() after close()
        # without advancing the cache.
        mh, ph = self.ck.held()
        ch = make_prompt_cache(mh)
        dech = PipelinedDecoder(adapter_for(mh, None), ph, ch, k_max=2,
                                adaptive=False, self_gate=False)
        self.assertTrue(dech.one_forward)
        dech.close()
        with self.assertRaises(RuntimeError):
            dech.step([1], 0)
        self.assertEqual(ch[0].offset, 0)

    def _decode(self, context, head=_MuteHead, plain=False, held=False, **kw):
        """(decoder, the head's first row, context(seq)) on the toy streamed,
        or with every expert held."""
        m, pools = self.ck.held() if held else self.ck.streaming(8)
        head = head and head(self.seq, _Clock())
        ad = adapter_for(m, head)
        cache = make_prompt_cache(m)
        logits, rows = ad.forward_taps(mx.array([PROMPT]), cache)
        mx.eval(logits)
        kw.setdefault("k_max", 4 if head else 1)
        dec = PipelinedDecoder(ad, pools, ad.views(cache), adaptive=False,
                               plain_fn=ad.plain if plain else None, **kw)
        row = None if rows is None else rows[:, -1:]
        return dec, row, context(self.seq)

    def test_a_copy_is_plain_decoding(self):
        # with a head that proposes nothing and with no head, as streams and
        # (every expert in memory) in one forward a step
        seq = self.seq
        for head, held in ((_MuteHead, False), (_MuteHead, True),
                           (None, False), (None, True)):
            dec, row, ctx = self._decode(lambda seq: PROMPT + seq, head,
                                         plain=head is None, held=held,
                                         k_copy=4)
            self.assertEqual(dec.one_forward, held)
            out = dec.generate(seq[0], row, len(PROMPT), N, context=ctx)
            self.assertEqual(out, seq[:N])
            self.assertEqual(toy.wrong_slots(self.ck.ref, dec.pools), [])
            lk = dec.lookup
            # (a copy is drafted from once it has predicted eight tokens;
            # the toy repeats itself: where three tokens occurred twice the
            # later place is followed, and may go on otherwise)
            self.assertGreater(lk.kept, N // 3)
            self.assertLess(lk.proposed - lk.kept, N // 6)
            self.assertGreater(dec.accepted_hist.get(4, 0), N // 8)

    def test_wrong_copies_are_rolled_back(self):
        rng = np.random.default_rng(0)

        def spoiled(seq):
            return PROMPT + [(_other(rng, t, toy.VOCAB) if i % 13 == 12 else t)
                             for i, t in enumerate(seq)]

        dec, row, ctx = self._decode(spoiled, self_gate=False, lookup=2)
        seq = self.seq
        with mock.patch.object(pipeline, "_LK_MIN", 4):
            out = dec.generate(seq[0], row, len(PROMPT), N, context=ctx)
        self.assertEqual(out, seq[:N])
        self.assertEqual(toy.wrong_slots(self.ck.ref, dec.pools), [])
        self.assertGreater(dec.lookup.proposed, dec.lookup.kept)
        self.assertGreater(dec.lookup.kept, 0)
        # the tokens of a copy reach the head with its next draft
        self.assertGreaterEqual(dec.ad.drafter.pos, N - 13)

    def test_lookup_setting(self):
        # STREAMLX_LOOKUP: the match length, or off
        for v, n in ((None, 3), ("", 3), ("0", 0), ("off", 0), ("False", 0),
                     ("no", 0), ("on", 3), ("yes", 3), ("5", 5), (" 2 ", 2)):
            self.assertEqual(pipeline._lookup_n(v), n, v)

    def test_counts_are_the_decode_s(self):
        # a decode's setup runs when it is called: one that ends before its
        # first id is read (a request for one token) leaves no copy counts
        # of the decode before
        dec, row, ctx = self._decode(lambda seq: PROMPT + seq, head=None,
                                     plain=True)
        dec.generate(self.seq[0], row, len(PROMPT), N, context=ctx)
        self.assertGreater(dec.lookup.kept, 0)
        dec.decode(self.seq[0], row, len(PROMPT), 1, context=ctx).close()
        self.assertEqual((dec.lookup.proposed, dec.lookup.kept), (0, 0))

    def test_width_follows_acceptance(self):
        dec, row, ctx = self._decode(lambda seq: PROMPT + seq, k_copy=16)
        dec.adaptive = True
        dec.lookup.reset(ctx)
        for t in self.seq[:3]:
            dec.lookup.push(t)
        # as many drafts as are each more likely kept than not, and no
        # more than the copy has predicted tokens
        for run, rate, drafts in ((16, pipeline._LK_PRIOR, 13), (16, 1.0, 15),
                                  (16, 0.9, 6), (16, 0.5, 1), (16, 0.0, 1),
                                  (8, 1.0, 8)):
            dec.lookup.run, dec.k_ctrl.calib[10] = run, rate
            self.assertEqual(len(dec._copied()[0]), drafts)

    def test_outside_the_gate(self):
        seq = self.seq
        dec, row, ctx = self._decode(lambda seq: PROMPT + seq, plain=True,
                                     self_gate=True)
        dec.gate.begin("off", hold=10**6)           # drafting held off
        charged = []
        account = dec.gate.account
        dec.gate.account = lambda dt, n: (charged.append(n), account(dt, n))
        out = dec.generate(seq[0], row, len(PROMPT), N, context=ctx)
        self.assertEqual(out, seq[:N])
        self.assertGreater(dec.lookup.kept, N // 3)
        self.assertFalse(dec.drafting)            # the gate's arm stands,
        self.assertEqual(set(charged), {1})       # charged its plain steps
        self.assertEqual(len(charged), dec.plain_steps)
        # without the copy every step is plain
        dec, row, _ = self._decode(lambda seq: PROMPT, plain=True,
                                   self_gate=True, lookup=0)
        dec.gate.begin("off", hold=10**6)
        out = dec.generate(seq[0], row, len(PROMPT), N, context=PROMPT)
        self.assertEqual(out, seq[:N])
        self.assertEqual(dec.plain_steps, N - 1)


@unittest.skipUnless(importlib.util.find_spec("mlx_lm.models.inkling2")
                     and mx.default_device() == mx.gpu,
                     "needs an mlx-lm with the inkling2 model, on the GPU "
                     "(MLX runs its experts' scale on the GPU only)")
class Inkling2(unittest.TestCase):
    """The Inkling 2 adapter: sliding windows written in place and
    convolution states rolled back, and a draft head's context rows (the
    residual entering layers 2 and 5, and the final output) from pipelined
    streams, plain steps and the model's own forward."""
    TAPS = (2, 5, 6)

    def test_rejected_drafts(self):
        import toy_inkling2 as ink

        n, prompt = 72, toy.prompt(14)
        prompt = [t % ink.VOCAB for t in prompt]
        ck = ink.Checkpoint()
        self.addCleanup(ck.close)
        ref = ck.stock()
        head = SimpleNamespace(tap_layers=self.TAPS)
        rad = adapter_for(ref, head)
        cache = ref.make_cache()
        logits, rows = rad.forward_taps(mx.array([prompt]), cache)
        mx.eval(logits, rows)
        seq, want, taps = [int(mx.argmax(logits[0, -1]).item())], [], []
        for _ in range(n):
            logits, row = rad.forward_taps(mx.array([[seq[-1]]]), cache)
            mx.eval(logits, row)
            want.append(logits[0, -1])
            taps.append(row)
            seq.append(int(mx.argmax(logits[0, -1]).item()))
        hidden = ink.TEXT["hidden_size"]
        for slots in (16, 8, 4):
            for wrong in (0.0, 0.4):
                with self.subTest(slots=slots, wrong=wrong):
                    rng = np.random.default_rng(0)
                    m, pools = ck.streaming(slots)
                    ad = adapter_for(m, head)
                    cache = m.make_cache()
                    with prefill_cache(cache):
                        mx.eval(m(mx.array([prompt]), cache=cache))
                    views = ad.views(cache)
                    dec = PipelinedDecoder(ad, pools, views, k_max=4,
                                           adaptive=False, self_gate=False)
                    i = same = rows_same = steps = rolled = 0
                    while i < n:
                        if steps % 7 == 6:     # the adapter's own plain step
                            lg, row = ad.plain(seq[i], views)
                            mx.eval(lg, row)
                            same += bool(mx.array_equal(lg[0, -1], want[i]))
                            rows_same += bool(mx.array_equal(row, taps[i]))
                            i, steps = i + 1, steps + 1
                            continue
                        toks, a = _drafts(rng, seq, i, n, 4, wrong, ink.VOCAB)
                        outs, hid, snaps = dec.step(toks, len(prompt) + i)
                        for j in range(a):
                            lg = ad.logits(hid[j][..., -hidden:])[0, -1]
                            same += (bool(mx.array_equal(lg, want[i + j]))
                                     and outs[j] == seq[i + j + 1])
                            rows_same += bool(mx.array_equal(hid[j],
                                                             taps[i + j]))
                        dec.rollback(snaps, a)
                        rolled += len(toks) - a
                        i, steps = i + a, steps + 1
                    self.assertEqual(same, n)
                    self.assertEqual(rows_same, n)
                    self.assertEqual(rolled > 0, wrong > 0)

    def test_copies_within_the_rollback(self):
        # copies as streams, no head, --draft-k past the positions whose
        # fourth convolution state the adapter keeps for a rollback: no step
        # takes more streams than that, and rejected copies leave plain
        # decoding's tokens
        import toy_inkling2 as ink

        n, prompt = 48, [t % ink.VOCAB for t in toy.prompt(14)]
        ck = ink.Checkpoint()
        self.addCleanup(ck.close)
        ref = ck.stock()
        seq, _ = toy.greedy(ref, prompt, n, ref.make_cache())
        rng = np.random.default_rng(0)
        spoiled = prompt + [(_other(rng, t, ink.VOCAB) if i % 13 == 12 else t)
                            for i, t in enumerate(seq)]
        m, pools = ck.streaming(8)
        ad = adapter_for(m, None)
        cache = m.make_cache()
        with prefill_cache(cache):
            mx.eval(m(mx.array([prompt]), cache=cache))
        dec = PipelinedDecoder(ad, pools, ad.views(cache), k_max=12,
                               plain_fn=ad.plain, adaptive=False,
                               self_gate=False)
        with mock.patch.object(pipeline, "_LK_MIN", 4):
            out = dec.generate(seq[0], None, len(prompt), n, context=spoiled)
        self.assertEqual(out, seq[:n])
        self.assertGreater(dec.lookup.proposed, dec.lookup.kept)   # rejected
        self.assertLessEqual(max(dec.k_hist), ad.max_streams)


def _has_loop() -> bool:
    if (importlib.util.find_spec("mlx_lm.models.inkling2") is None
            or mx.default_device() != mx.gpu):
        return False
    import toy_inkling2 as ink

    return ink.HAS_LOOP


@unittest.skipUnless(_has_loop(), "needs an mlx-lm with the looped inkling2 "
                     "(inkling2_loop), on the GPU")
class InklingLoop(unittest.TestCase):
    """Inkling 2 Mini's looped stack through the decoder, each step's
    drafts checked in one forward: what a step's rejected drafts were leaves
    no trace in the caches (what follows is bit for bit the same), with the
    sliding windows filling and full, after one rollback or two; and a
    decode with the checkpoint's head ends with the caches where the server
    expects them."""
    TAPS = (2, 5, 10)

    @classmethod
    def setUpClass(cls):
        import toy_inkling2 as ink

        cls.ink = ink
        cls.ck = ink.Checkpoint(loop=True)

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    def test_rejected_drafts_leave_no_trace(self):
        ink, rng = self.ink, np.random.default_rng(0)
        for slots in (16, 4):
            m, _pools = self.ck.streaming(slots)
            ad = adapter_for(m, SimpleNamespace(tap_layers=self.TAPS))
            self.assertTrue(ad.batched)
            for n in (4, 14):                # windows of 8: filling, full
                prompt = [t % ink.VOCAB for t in toy.prompt(n)]
                for K, keep in ((2, 1), (4, 1), (4, 3), (5, 2)):
                    with self.subTest(slots=slots, prompt=n, K=K, keep=keep):
                        got = []
                        for variant in range(3):
                            cache = m.make_cache()
                            views = ad.views(cache)
                            with prefill_cache(cache):
                                mx.eval(ad.forward_taps(mx.array([prompt]),
                                                        cache))
                            junk = rng.integers(0, ink.VOCAB, K - keep)
                            toks = [7, 11, 13, 17][:keep] + junk.tolist()
                            _, _, rec = ad.verify(toks, views)
                            if variant == 2:         # the decode loop's two
                                ad.rollback(views, rec, keep + 1)
                            ad.rollback(views, rec, keep)
                            # what follows: a plain step (in place in the
                            # windows), a step with a rejected draft, another
                            after = list(ad.plain(37, views))
                            lg, rows, rec = ad.verify([23, 29, 31], views)
                            ad.rollback(views, rec, 2)
                            after += [lg, rows, *ad.plain(41, views)]
                            mx.eval(after)
                            got.append((ad.offset(views), *after))
                        for g in got:
                            self.assertEqual(g[0], n + keep + 4)
                            for x, y in zip(g[1:], got[0][1:]):
                                self.assertTrue(mx.array_equal(x, y))

    def test_next_layer_links_follow_the_loop(self):
        """Prefill reads ahead for the layer that runs next: every layer of
        the looped toy (layers 2 and 3 run three times) points at the one
        after it but the loop's last, which is followed by layer 2 on two
        passes and by layer 4 on the third."""
        m, _pools = self.ck.streaming(8)
        ws = [layer.mlp.experts for layer in m.layers]
        # (by identity: a module's == compares what it holds)
        nxt = [next((i for i, v in enumerate(ws) if v is w._next), None)
               for w in ws]
        self.assertEqual(nxt, [1, 2, 3, None, 5, None])

    def test_decode_with_the_head(self):
        from streamlx.inkling2 import Inkling2LoopAdapter
        from streamlx.pipeline_adapters import load_drafter

        ink = self.ink
        m, pools = self.ck.streaming(8)
        ad = adapter_for(m, load_drafter(self.ck.dir, m))
        self.assertIsInstance(ad, Inkling2LoopAdapter)
        prompt = [t % ink.VOCAB for t in toy.prompt(14)]
        for n, early in ((40, False), (9, True)):
            cache = m.make_cache()
            views = ad.views(cache)
            ad.reset_drafter()
            with prefill_cache(cache):
                logits, rows = ad.forward_taps(mx.array([prompt]), cache)
            mx.eval(logits, rows)
            ad.prime_pairs(rows[:, :-1], None)
            dec = PipelinedDecoder(ad, pools, views, k_max=4,
                                   plain_fn=ad.plain, adaptive=False,
                                   self_gate=False)
            self.assertTrue(dec.one_forward)
            first = int(mx.argmax(logits[0, -1]).item())
            if early:                         # a server's request that ends
                out, gen = [first], dec.decode(first, rows[:, -1:],
                                               len(prompt), 10**6)
                for t in gen:
                    out.append(t)
                    if len(out) == n:
                        break
                gen.close()
            else:
                out = dec.generate(first, rows[:, -1:], len(prompt), n)
            with self.subTest(n=n, early=early):
                self.assertEqual(len(out), n)
                self.assertTrue(all(0 <= t < ink.TEXT["vocab_size"]
                                    for t in out))
                self.assertGreater(dec.draft_tried, 0)
                # the cache holds the prompt and every token out but the
                # last, which it holds too when a later stream ran it
                self.assertIn(ad.offset(views) - len(prompt), (n - 1, n))


class Controllers(unittest.TestCase):
    """SelfGate and AdaptiveK state machines tested in isolation."""

    def test_self_gate_probe_early_abort_backoff_and_reset(self):
        g = pipeline.SelfGate(True, probe=6, min_samples=3, early=0.15,
                              hold=10, hold_max=40, margin=0.02)
        self.assertFalse(g.drafting)
        # 2 cold + 1 settle + 6 off samples at 1.0 s/tok -> flips to on
        for _ in range(9):
            g.account(1.0, 1)
        self.assertTrue(g.drafting)
        self.assertEqual(g.spt["off"], 1.0)
        # 1 settle + 3 slow on samples (1.5 s/tok > 1.15) -> early abort to off
        for _ in range(4):
            g.account(1.5, 1)
        self.assertFalse(g.drafting)
        self.assertEqual(g.hold_cur, 10)
        self.assertEqual(g.decisions[-1][2], "off")
        # Drain hold -> re-probes on -> early abort again -> hold doubles to 20
        g.account(1.0, 10)
        self.assertTrue(g.drafting)
        for _ in range(4):
            g.account(1.5, 1)
        self.assertFalse(g.drafting)
        self.assertEqual(g.hold_cur, 20)
        g.reset()
        self.assertEqual((g.spt, g.hold_cur, g.drafting),
                         ({"on": None, "off": None}, 10, False))

    def test_adaptive_k_exploration_and_selection(self):
        kc = pipeline.AdaptiveK(True, explore_every=10)
        # Cold first 2 steps ignored by learn_time
        kc.learn_time(2, 9.0)
        kc.learn_time(2, 9.0)
        self.assertEqual(kc.t_step, {})
        for _ in range(3):
            kc.learn_time(2, 1.0)
        # With low conf best_k is 2, so unmeasured K=3 (<3 samples) is explored
        k, explored = kc.choose_k([0.1, 0.1])
        self.assertEqual((k, explored), (3, True))
        for _ in range(3):
            kc.learn_time(3, 1.1)
        # High conf: K=3 gives 1+0.9+0.81=2.71 tok / 1.1s > K=2 (1.9/1.0)
        k, explored = kc.choose_k([0.9, 0.9])
        self.assertEqual((k, explored), (3, False))
        # Low conf: K=2 wins
        k, explored = kc.choose_k([0.1, 0.1])
        self.assertEqual((k, explored), (2, False))
        kc.reset_times()
        self.assertEqual(kc.t_step, {})
        self.assertEqual(kc.copy_width(0, 10), 0)
        self.assertEqual(kc.copy_width(5, 0), 0)

    def test_vlm_drafter_pending_trim_and_patched_attrs(self):
        """VlmDrafter.prime_pairs keeps the last _keep rows primed (checked:
        their values and the _drop offset; not that an oversized chunk's own
        buffer is let go), and patched_attrs restores what it set, also when
        the body raises or a later attribute cannot be set."""
        from streamlx.pipeline_adapters import VlmDrafter, patched_attrs

        d = object.__new__(VlmDrafter)
        d._keep = 5
        d.pending = []
        d._drop = 0
        a = mx.arange(3).reshape(1, 3, 1)
        b = mx.arange(3, 7).reshape(1, 4, 1)
        c = mx.arange(7, 9).reshape(1, 2, 1)
        for h in (a, b, c):
            d.prime_pairs(h)
        # Kept without chaining lazy concatenations/slices: last 5 are 4..8
        cat = mx.concatenate(d._pending_parts(), axis=1).reshape(-1).tolist()
        self.assertEqual(cat, [4, 5, 6, 7, 8])
        self.assertEqual(d._drop, 1)
        # An oversized chunk leaves only its last _keep rows, _drop back at 0
        d.prime_pairs(mx.arange(10, 22).reshape(1, 12, 1))
        cat2 = mx.concatenate(d._pending_parts(), axis=1).reshape(-1).tolist()
        self.assertEqual(cat2, [17, 18, 19, 20, 21])
        self.assertEqual(d._drop, 0)

        box = SimpleNamespace(x=1, y=2)
        with self.assertRaises(RuntimeError):
            with patched_attrs((box, "x", 10), (box, "y", 20)):
                self.assertEqual((box.x, box.y), (10, 20))
                raise RuntimeError("boom")
        self.assertEqual((box.x, box.y), (1, 2))

        class _ReadOnly:
            @property
            def ro(self):
                return 7

        ro = _ReadOnly()
        with self.assertRaises(AttributeError):
            with patched_attrs((box, "x", 99), (ro, "ro", 8)):
                pass
        self.assertEqual(box.x, 1)

    def test_decoder_gate_controls_forward_to_self_gate(self):
        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        m, pools = ck.streaming(8)
        ad = adapter_for(m, None)
        dec = PipelinedDecoder(ad, pools, [], k_max=3, plain_fn=ad.plain,
                               self_gate=True)
        # Benchmark pattern (e.g. f172_small.py): toggle self_gate, _g_begin,
        # drafting, and gate_probe/gate_min/gate_hold directly on decoder.
        dec.gate_probe = 6
        dec.gate_min = 3
        dec.gate_early = 0.25
        dec.gate_hold = 32
        dec.gate_hold_max = 128
        dec.gate_margin = 0.05
        self.assertEqual(
            (dec.gate.probe, dec.gate.min_samples, dec.gate.early,
             dec.gate.hold, dec.gate.hold_max, dec.gate.margin),
            (6, 3, 0.25, 32, 128, 0.05))
        dec.self_gate = True
        dec._g_begin("on")
        self.assertTrue(dec.drafting and dec.gate.drafting)
        dec.self_gate = False
        self.assertFalse(dec.self_gate or dec.gate.enabled)
        dec.drafting = False
        self.assertFalse(dec.drafting or dec.gate.drafting)
        self.assertIs(dec._g_spt, dec.gate.spt)
        self.assertIs(dec._g_decisions, dec.gate.decisions)
        dec._g_hold_cur = 64
        self.assertEqual(dec.gate.hold_cur, 64)


if __name__ == "__main__":
    unittest.main()
