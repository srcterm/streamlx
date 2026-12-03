"""A served request: its tokens are the stock loop's greedy ones, and its
prompt cache must end where the stock loop leaves it (after the last token
out, run once), because the next turn continues from it. A pipelined step
can have run that token already."""
import importlib.util
import types
import unittest

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache

import toy
from streamlx import serve
from streamlx.pipeline import PipelinedDecoder
from streamlx.pipeline_adapters import adapter_for, headless_adapter

PROMPT = toy.prompt(8)


class _Head:
    """A draft head that proposes the stock continuation: every draft is
    accepted, so requests end inside a step as well as at its end."""
    tap_layers = (3,)

    def __init__(self, seq):
        self.seq, self.pos = seq, 0

    def reset(self):
        self.pos = 0

    def prime_pairs(self, hidden, next_ids=None):
        self.pos += int(hidden.shape[1])

    def draft(self, pairs, depth):
        self.pos += len(pairs)
        toks = list(self.seq[self.pos - len(PROMPT) + 1:][:depth])
        return toks, [0.9] * len(toks)


class _Detokenizer:
    last_segment = ""

    def reset(self):
        pass

    def add_token(self, _token):
        pass

    def finalize(self):
        pass


class _Tokenizer:
    eos_token_ids = ()
    detokenizer = _Detokenizer()


class RequestEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint()
        cls.stream = mx.new_stream(mx.default_device())

    @classmethod
    def tearDownClass(cls):
        cls.ck.close()

    @staticmethod
    def caches(model, window):
        if window is None:
            return [KVCache() for _ in model.layers]
        return [RotatingKVCache(max_size=window, keep=0) for _ in model.layers]

    def stock(self, window, n):
        """(seq, cache) of the stock loop: the prompt but its last token,
        that token, then each of the n tokens out, once."""
        cache = self.caches(self.ck.ref, window)
        mx.eval(self.ck.ref(mx.array([PROMPT[:-1]]), cache=cache))
        seq, _ = toy.greedy(self.ck.ref, PROMPT[-1:], n, cache)
        return seq, cache

    def test_cache_ends_after_the_last_token(self):
        ref, nxt = self.ck.ref, 7
        for window in (None, 4, 8):           # the prompt is 8 tokens
            seq, _ = self.stock(window, 16)
            for n in (2, 3, 4, 5, 7, 12):
                with self.subTest(window=window, tokens=n):
                    _, want = self.stock(window, n)
                    m, pools = self.ck.streaming(8)
                    ad = adapter_for(m, _Head(seq))
                    cache = self.caches(m, window)
                    dec = PipelinedDecoder(ad, pools, None, k_max=3,
                                           adaptive=False, plain_fn=ad.plain,
                                           self_gate=False)
                    out = [r.token for r in serve._pipelined(dec, dict(
                        model=m, tokenizer=_Tokenizer(), prompt_cache=cache,
                        prompt=list(PROMPT), max_tokens=n,
                        stream=self.stream))]
                    self.assertEqual(out, seq[:n])
                    self.assertGreater(dec.draft_ok, 0)
                    self.assertEqual(dec.cache, [])  # (the decoder lives on)
                    self.assertEqual(cache[0].offset, want[0].offset)
                    self.assertEqual(ad.offset(cache), len(PROMPT) + n)
                    a = ref(mx.array([[nxt]]), cache=want)
                    b = m(mx.array([[nxt]]), cache=cache)
                    self.assertTrue(bool(mx.array_equal(a, b)))

    def test_nested_caches(self):
        # DeepSeek-V3.2's layers each hold a CacheList (its attention's and
        # its indexer's): the tokens taken in are its members' count, so a
        # request closed after n tokens does not run the last one again where
        # a plain step queued ahead (every expert held) already did
        if importlib.util.find_spec("mlx_lm.models.deepseek_v32") is None:
            self.skipTest("no deepseek_v32 in this mlx-lm")
        ck = toy.Checkpoint(args=toy.SHAPES["deepseek_v32"])
        self.addCleanup(ck.close)
        m, pools = ck.held()
        ad = headless_adapter(m, pools)
        for n in (2, 3, 5):
            with self.subTest(tokens=n):
                cache = make_prompt_cache(m)
                dec = PipelinedDecoder(ad, pools, [], k_max=1,
                                       plain_fn=ad.plain)
                gen = serve._pipelined(dec, dict(
                    model=m, tokenizer=_Tokenizer(), prompt_cache=cache,
                    prompt=PROMPT[:3], max_tokens=64, stream=self.stream))
                for _ in range(n):
                    next(gen)
                gen.close()
                self.assertEqual(dec.cache, [])
                self.assertEqual(cache[1][0].offset, 3 + n)
                self.assertEqual(ad.offset(cache), 3 + n)


class GreedyAsStock(unittest.TestCase):
    """The decoder takes mlx-lm's greedy token: the argmax of the
    log-probabilities, not of the logits. Two bf16 logits a step apart can
    normalize to one value, and then the first id wins (the bf16 toy's
    prompt [29] on the GPU: 71 by stock, the logits' argmax 159)."""

    def test_rule(self):
        from mlx_lm.sample_utils import make_sampler

        from streamlx.pipeline_adapters import greedy

        sampler, apart = make_sampler(0.0), 0
        for s in range(200):
            x = (mx.random.normal((4, 256), key=mx.random.key(s)) * 0.5
                 ).astype(mx.bfloat16)
            want = [sampler(r - mx.logsumexp(r, keepdims=True)).item()
                    for r in (x[i:i + 1] for i in range(4))]
            self.assertEqual(greedy(x).tolist(), want)     # each row alone
            self.assertEqual([greedy(x[i]).item() for i in range(4)], want)
            apart += sum(a != b for a, b in
                         zip(want, mx.argmax(x, axis=-1).tolist()))
        self.assertGreater(apart, 0)          # (rows where the two differ)

    def test_served(self):
        ck = toy.Checkpoint(dtype=mx.bfloat16)
        self.addCleanup(ck.close)
        m, pools = ck.held()
        ad = headless_adapter(m, pools)
        stream = mx.new_stream(mx.default_device())
        for prompt in ([29], PROMPT):
            with self.subTest(prompt=prompt):
                want, _ = toy.greedy(ck.ref, prompt, 7)
                dec = PipelinedDecoder(ad, pools, [], k_max=1,
                                       plain_fn=ad.plain)
                out = [r.token for r in serve._pipelined(dec, dict(
                    model=m, tokenizer=_Tokenizer(),
                    prompt_cache=make_prompt_cache(m), prompt=prompt,
                    max_tokens=8, stream=stream))]
                self.assertEqual(out, want)


class PoolsGrowBack(unittest.TestCase):
    """--memory-gib's pool sizing: a prompt chunk that takes less from the
    pools than the regrow threshold must not leave a model that fits short
    of its experts for good (it decodes from memory only while every pool
    holds its layer's)."""

    def test_whole_again(self):
        from streamlx.integrate import pool_bytes, resize_pools
        from streamlx.pool import all_held

        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        _, pools = ck.streaming(8)
        every = sum(p.n_experts * p.expert_bytes for p in pools.values())
        resize_pools(pools, every)
        self.assertTrue(all_held(pools))
        gov = serve.MemoryGovernor(budget_bytes=2 * every,
                                   hyst=every // 8, grow=every)
        gov.fit_pools(pools, 0.75 * every, "a prompt chunk")
        self.assertFalse(all_held(pools))
        self.assertLess(pool_bytes(pools), every)
        # short of the regrow threshold and of every expert: as it is
        have = pool_bytes(pools)
        gov.fit_pools(pools, 0.9 * every, "decoding")
        self.assertEqual(pool_bytes(pools), have)
        # room for every expert again, still less than grow more
        gov.fit_pools(pools, 1.05 * every, "decoding")
        self.assertTrue(all_held(pools))


class CacheGrowth(unittest.TestCase):
    """--memory-gib's bytes a token: what a request adds to the cache, the
    attention rows; not the rows a prompt chunk leaves in a window for its
    own attention, which go at the next token (Inkling 2's windows are
    restored from the SSD holding only their window: counted, a 4,000-token
    chunk looked like 196 KB a token where the cache grew by 33)."""

    def test_windows_do_not_grow(self):
        from mlx_lm.models.cache import ArraysCache, CacheList

        def rows(n):
            return mx.zeros((1, 2, n, 16))

        cache = [CacheList(RotatingKVCache(max_size=8), ArraysCache(1)),
                 CacheList(KVCache(), ArraysCache(1))]
        for c in cache:
            c[0].update_and_fetch(rows(8), rows(8))
            c[1][0] = mx.zeros((1, 3, 16))
        gov = serve.MemoryGovernor()
        kv0 = cache[1][0].nbytes
        gov.gb0 = serve._grown_bytes(cache)
        for c in cache:                   # a prompt chunk of 300 tokens
            c[0].update_and_fetch(rows(300), rows(300))
        self.assertGreater(cache[0][0].keys.shape[2], 8)
        gov.measure_slope(serve._grown_bytes(cache), 300)
        # the attention rows' buffer, which grows 256 rows at a time
        self.assertEqual(gov.slope, (cache[1][0].nbytes - kv0) / 300)
        self.assertLess(gov.slope, 1.5 * 2 * rows(1).nbytes)

    def test_prefill_prompt_primes_per_chunk_and_matches_stock(self):
        from streamlx.pipeline_adapters import greedy
        from streamlx.session import prefill_prompt

        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        prompt = toy.prompt(12)
        ref_cache = make_prompt_cache(ck.ref)
        ref_lg = ck.ref(mx.array([prompt]), cache=ref_cache)
        mx.eval(ref_lg)
        want_first = int(mx.argmax(ref_lg[0, -1]).item())

        primed = []

        class _RecHead:
            tap_layers = (3,)

            def reset(self):
                primed.clear()

            def prime_pairs(self, hidden, next_ids=None):
                primed.append((int(hidden.shape[1]),
                               next_ids.reshape(-1).tolist()))

        m, _ = ck.held()
        ad = adapter_for(m, _RecHead())
        cache = make_prompt_cache(m)
        done, first, last_h = prefill_prompt(
            m, cache, prompt, [5, 4, 3], adapter=ad, eval_last=True)
        self.assertEqual((done, first), (12, want_first))
        self.assertEqual(last_h.shape[1], 1)
        # Chunk 0 (5 rows -> prompt[1:6]), chunk 1 (4 rows -> prompt[6:10]),
        # chunk 2 (2 of 3 rows -> prompt[10:12], final row returned as last_h)
        self.assertEqual([n for n, _ in primed], [5, 4, 2])
        self.assertEqual([t for _, ts in primed for t in ts], prompt[1:])

        # Full-prompt prefill with eval_last=False and a trailing 1-token chunk
        # must never pass an empty next_ids array to prime_pairs.
        primed.clear()

        class _StrictHead(_RecHead):
            def prime_pairs(self, hidden, next_ids=None):
                if next_ids is None or next_ids.size == 0 or int(
                        hidden.shape[1]) != int(next_ids.shape[1]):
                    raise ValueError("mismatched or empty pair")
                super().prime_pairs(hidden, next_ids)

        ad_strict = adapter_for(m, _StrictHead())
        done2, first2, last_h2 = prefill_prompt(
            m, make_prompt_cache(m), prompt, [7, 4, 1],
            adapter=ad_strict, eval_last=False)
        self.assertEqual((done2, first2), (12, None))
        self.assertEqual(last_h2.shape[1], 1)
        self.assertEqual([n for n, _ in primed], [7, 4])
        self.assertEqual([t for _, ts in primed for t in ts], prompt[1:])

        # Early stop from after_chunk with eval_last=True still returns the
        # greedy next token at the stop position.
        want_at_4 = int(greedy(ck.ref(mx.array([prompt[:4]]))[0, -1]).item())
        done_early, tok_early, _ = prefill_prompt(
            m, make_prompt_cache(m), prompt, [4, 4, 4],
            eval_last=True, after_chunk=lambda *_a: [])
        self.assertEqual((done_early, tok_early), (4, want_at_4))

        with self.assertRaises(ValueError):
            prefill_prompt(m, make_prompt_cache(m), prompt, [0])
        with self.assertRaises(ValueError):
            prefill_prompt(m, make_prompt_cache(m), prompt, [len(prompt) + 1])
        with self.assertRaises(ValueError):
            prefill_prompt(m, make_prompt_cache(m), prompt, [4, 4],
                           after_chunk=lambda *_a: [len(prompt)])

    def test_load_session_closes_resources_on_drafter_failure(self):
        from unittest import mock

        from streamlx import session

        closed = []
        dummy_model = types.SimpleNamespace(close=lambda: closed.append("model"))
        dummy_reader = types.SimpleNamespace(close=lambda: closed.append("reader"))
        with mock.patch.object(
                session, "load_streaming_model",
                return_value=(dummy_model, object(), {}, dummy_reader)), \
                mock.patch.object(
                    session, "default_draft", return_value=("/bad/head", 3)), \
                mock.patch.object(
                    session, "load_drafter",
                    side_effect=FileNotFoundError("missing head")):
            with self.assertRaises(FileNotFoundError):
                session.load_session("/fake/model", 2**30,
                                     draft_head="/bad/head")
        self.assertEqual(closed, ["model", "reader"])

        # Auto draft-head fallback resets draft_k to 0 so headless decoding
        # does not arm SelfGate with a stale k > 1.
        with mock.patch.object(
                session, "load_streaming_model",
                return_value=(dummy_model, object(), {}, dummy_reader)), \
                mock.patch.object(
                    session, "default_draft", return_value=("/bad/head", 6)), \
                mock.patch.object(
                    session, "load_drafter",
                    side_effect=RuntimeError("head unavailable")), \
                mock.patch.object(
                    session, "headless_adapter", return_value=object()):
            sess = session.load_session("/fake/model", 2**30, draft_head="auto")
        self.assertIsNone(sess.drafter)
        self.assertEqual(sess.draft_k, 0)

    def test_load_streaming_model_closes_what_it_opened(self):
        """A streaming load that fails once the model is built closes the
        model's own readers and, once it is open, the expert reader, then
        raises: load_session's cleanup starts only after it returns, and
        serve loads again on the next request."""
        from unittest import mock

        from streamlx import integrate

        closed = []
        model = types.SimpleNamespace(layers=[],
                                      close=lambda: closed.append("model"))
        reader = types.SimpleNamespace(close=lambda: closed.append("reader"))

        def loader(_dir, tokenizer_config=None, model_config=None):
            return model, object()

        with mock.patch.object(integrate, "SafetensorsIndex",
                               side_effect=OSError("bad header")):
            with self.assertRaises(OSError):
                integrate.load_streaming_model("/fake/model", 2**30, k=2,
                                               loader=loader)
        self.assertEqual(closed, ["model"])
        closed.clear()
        with mock.patch.object(integrate, "SafetensorsIndex"), \
                mock.patch.object(integrate, "ExpertReader",
                                  return_value=reader), \
                mock.patch.object(integrate, "_wrap_moe_layers",
                                  side_effect=RuntimeError("wrap failed")):
            with self.assertRaises(RuntimeError):
                integrate.load_streaming_model("/fake/model", 2**30, k=2,
                                               loader=loader)
        self.assertEqual(closed, ["model", "reader"])

    def test_load_failure_preserves_auto_budget(self):
        """A load that fails once its session is up (here the first pool
        resize) closes the session and leaves budget_bytes unset, so the
        next load computes the automatic budget again from the same start.
        (The budget was committed last before MemoryGovernor too: that part
        guards the order.)"""
        from unittest import mock

        from streamlx import session

        G = 2**30
        gov = serve.MemoryGovernor(memory_bytes=28 * G, budget_bytes=None,
                                   mlx_cache_bytes=2 * G)
        prov = object.__new__(serve.StreamingModelProvider)
        prov.cli_args = types.SimpleNamespace(
            use_default_chat_template=False, chat_template_args={})
        prov.model = prov.tokenizer = prov.model_key = None

        closed = []
        load_budgets = []
        resize_targets = []

        def fake_load(model_dir, initial_budget_bytes, **_kw):
            load_budgets.append(initial_budget_bytes)
            pool = types.SimpleNamespace(n_slots=4, n_experts=8)
            tok = types.SimpleNamespace(chat_template=None,
                                        default_chat_template=None)
            return session.StreamingSession(
                model=types.SimpleNamespace(close=lambda: closed.append("m")),
                tokenizer=tok, pools={0: pool},
                reader=types.SimpleNamespace(close=lambda: closed.append("r")),
                drafter=None, adapter=None, draft_k=0)

        def fake_resize(_pools, target):
            resize_targets.append(target)
            if len(resize_targets) == 1:
                raise RuntimeError("resize oom")
            return int(target)

        old_gov = serve._GOV
        old_state = dict(serve._STATE)
        serve._GOV = gov
        try:
            with mock.patch.object(serve, "load_session",
                                   side_effect=fake_load), \
                    mock.patch.object(serve, "budget_within",
                                      return_value=24 * G), \
                    mock.patch.object(serve, "resize_pools",
                                      side_effect=fake_resize), \
                    mock.patch.object(serve.chat_formats, "reply_framing",
                                      return_value=False), \
                    mock.patch.object(serve.chat_formats, "generation_suffix",
                                      return_value=[]):
                with self.assertRaises(RuntimeError):
                    prov._load("/fake/model")
                # Failed resize closed session and kept automatic mode intact
                self.assertEqual(closed, ["m", "r"])
                self.assertIsNone(gov.budget_bytes)
                # Retry starts at 1 GiB and requests 20 GiB again (not 24 GiB)
                prov._load("/fake/model")
                self.assertEqual(load_budgets, [1 * G, 1 * G])
                self.assertEqual(resize_targets, [20 * G, 20 * G])
                self.assertEqual(gov.budget_bytes, 24 * G)
        finally:
            serve._GOV = old_gov
            serve._STATE.clear()
            serve._STATE.update(old_state)

    def test_pipelined_ignores_progress_callback_return_value(self):
        """The pipelined path reports prefill progress through the request's
        prompt_progress_callback, and what the callback returns (here True)
        is not taken as a new chunk plan: the tokens are stock greedy's and
        the last report is the whole prompt."""
        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        seq, _ = toy.greedy(ck.ref, PROMPT, 4)
        m, pools = ck.held()
        ad = headless_adapter(m, pools)
        dec = PipelinedDecoder(ad, pools, [], k_max=1, plain_fn=ad.plain)
        seen = []

        def noisy_cb(done, total):
            seen.append((done, total))
            return True  # non-None return must not overwrite chunk plan

        out = [r.token for r in serve._pipelined(dec, dict(
            model=m, tokenizer=_Tokenizer(), prompt_cache=make_prompt_cache(m),
            prompt=list(PROMPT), max_tokens=4, prefill_step_size=3,
            prompt_progress_callback=noisy_cb,
            stream=mx.new_stream(mx.default_device())))]
        self.assertEqual(out, seq[:4])
        self.assertTrue(seen and seen[-1] == (len(PROMPT), len(PROMPT)))


class TokenLogprob(unittest.TestCase):
    """The plain path's log-probabilities for mlx-lm's server: the chosen
    token's comes from the token's own step (the request's sampler computes
    it), with the value an index into the array gives; other uses reach the
    array."""

    def _steps(self, dtype, n=4):
        args = types.SimpleNamespace(temperature=0.0, top_p=1.0, top_k=0,
                                     min_p=0.0, xtc_probability=0.0,
                                     xtc_threshold=0.0)
        tok = types.SimpleNamespace(eos_token_ids=[0], encode=lambda s: [1])
        real = serve._orig_sampler
        serve._orig_sampler = lambda a, t: (lambda lp: mx.argmax(lp, axis=-1))
        try:
            sampler = serve._recording_sampler(args, tok)
        finally:
            serve._orig_sampler = real
        mx.random.seed(3)
        out = []
        for _ in range(n):               # generate_step: sample, then yield
            x = mx.random.normal((1, 50)).astype(dtype)
            logprobs = x - mx.logsumexp(x, keepdims=True)
            y = sampler(logprobs)
            mx.eval(y)
            out.append(types.SimpleNamespace(token=y.item(),
                                             logprobs=logprobs.squeeze(0)))
        return out

    def test_value_and_order(self):
        for dtype in (mx.float32, mx.bfloat16):
            steps = self._steps(dtype)
            arrays = [s.logprobs for s in steps]
            for r, a in zip(serve._host_logprobs(iter(steps)), arrays):
                self.assertIsInstance(r.logprobs, serve._HostLogprobs)
                self.assertEqual(r.logprobs[r.token].item(),
                                 a[r.token].item())
                other = (r.token + 1) % 50
                self.assertEqual(r.logprobs[other].item(), a[other].item())
                self.assertEqual((-r.logprobs).tolist(), (-a).tolist())
                self.assertEqual(r.logprobs.shape, a.shape)

    def test_without_a_recorded_step(self):
        steps = self._steps(mx.float32, 2)
        serve._STATE["picked"].clear()       # e.g. another generator's
        for r in serve._host_logprobs(iter(steps)):
            self.assertIsInstance(r.logprobs, mx.array)

    def test_attention_probe_preserves_peak_memory(self):
        from streamlx import attention

        attention.reset_peak_memory()
        big = mx.zeros((16 * 1024 * 1024,), dtype=mx.float32)  # 64 MiB
        mx.eval(big)
        before = mx.get_peak_memory()
        del big
        mx.clear_cache()
        key = (64, 64, mx.float16, True, "causal")
        attention._BUILDS.pop(key, None)
        attention._builds_scores(*key)
        self.assertGreaterEqual(attention.peak_memory(), before)
        attention.reset_peak_memory()


if __name__ == "__main__":
    unittest.main()
