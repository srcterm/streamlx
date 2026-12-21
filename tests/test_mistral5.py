"""Mistral 5 (streamlx.mistral5): a tiny random checkpoint in the layout of
the Hub's exports (mxfp4 experts with no gate, an 8-bit embedding and head,
everything under `language_model.`, an MTP head with its own experts and a
vision encoder the language model leaves on disk) built by the port's
loader. Streamed, it gives the resident model's logits bit for bit: a
prompt past the indexer's top-k on the sorted kernel, decode steps, two
slots a layer and every expert held; drafts by copy give greedy decoding's
tokens. Pipelined with the MTP head (mistral5_mtp), each stream computes
its token as the model's forward does, bit for bit, wrong drafts rolled
back; the head's context without outputs fills its cache as its forward
would. The sparse attention matches a row-by-row reference however its
rows are split into calls, and the DeltaProduct on mlx-lm's gated-delta
kernel (ops on the CPU) a token-by-token one; the conv window it keeps
holds none of the call's input."""
import gc
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import toy
from streamlx import mistral5 as m5
from streamlx import mistral5_mtp as mt
from streamlx.integrate import (
    _checkpoint_loader,
    load_streaming_model,
    resize_pools,
)
from streamlx.pipeline_adapters import greedy

MTP = {"n_layers": 1, "depth": 3, "norm_strategy": "megatron",
       "is_moe": True, "shortcut_moe": True, "nope": "nope",
       "target_activation_layers": "-1", "dspark": None,
       "dsa": {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}}
TEXT = dict(model_type="mistral_large5", vocab_size=256, hidden_size=64,
            intermediate_size=128, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32,
            hybrid_layer_pattern="M-*EMEM*E",
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=16,
            n_routed_experts=16, num_experts_per_tok=4,
            moe_intermediate_size=64, moe_latent_size=32,
            index_topk=8, index_n_heads=2, index_head_dim=32, mtp_config=MTP)
MXFP4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
AFFINE8 = {"group_size": 64, "bits": 8, "mode": "affine"}
FP32 = ("A_log", "dt_bias", "_logit", "router_biases")
# the head's 8-bit layers, as the Hub's export has them (its latent up
# projection too there; here its 32 inputs are no whole 64-group)
HEAD_8BIT = ("qkv_proj", "o_proj", "wq_b", "shared_experts.w1",
             "shared_experts.w2", "routed_expert_down_proj")
SHARD = "model-00001-of-00001.safetensors"


def _randomized(m):
    """m's parameters at random: float32 logits and biases, norms off one."""
    params = dict(tree_flatten(m.parameters()))
    for k, v in params.items():
        if k.endswith(FP32):
            params[k] = 0.5 * mx.random.normal(v.shape)
        elif k.endswith("weight") and v.ndim == 1:      # norms off one
            params[k] = (1 + 0.1 * mx.random.normal(v.shape)).astype(v.dtype)
    m.update(tree_unflatten(list(params.items())))


def _write_checkpoint(root: str, seed: int = 0, **overrides) -> None:
    mx.random.seed(seed)
    text = {**TEXT, **overrides}
    m = m5.Mistral5Text(m5.ModelArgs.from_dict(text))
    m.set_dtype(mx.bfloat16)
    _randomized(m)
    table = {}

    def pred(path, _module):
        if path.endswith(("switch_mlp.w1", "switch_mlp.w2")):
            table[path] = MXFP4
            return MXFP4
        return path.endswith(("embed_tokens", "lm_head")) and AFFINE8

    nn.quantize(m, class_predicate=pred)
    weights = dict(tree_flatten(m.parameters()))
    head = mt.MTPHead(m.language_model.args, MTP)
    head.set_dtype(mx.bfloat16)
    _randomized(head)

    def head_pred(path, _module):
        spec = (MXFP4 if path.endswith(("switch_mlp.w1", "switch_mlp.w2"))
                else AFFINE8 if path.endswith(HEAD_8BIT) else None)
        if spec is not None:
            table[mt.PREFIX + path] = spec
        return spec or False

    nn.quantize(head, class_predicate=head_pred)
    weights.update((mt.PREFIX + k, v)
                   for k, v in tree_flatten(head.parameters()))
    # what the language model leaves on disk
    weights["vision_tower.ln_pre.weight"] = mx.ones((32,))
    mx.save_safetensors(os.path.join(root, SHARD), weights,
                        metadata={"format": "mlx"})
    with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": dict.fromkeys(weights, SHARD)},
                  f)
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"model_type": "mistral_large5", "eos_token_id": 2,
                   "text_config": text,
                   "quantization": {**AFFINE8, **table}}, f)


def _run(model, ids, steps=6):
    """The prompt's logits, then each decode step's (the prompt's own
    continuation fed back, the same for every model)."""
    cache = model.make_cache()
    out = [model(mx.array([ids]), cache=cache)]
    for t in ids[:steps]:
        out.append(model(mx.array([[t]]), cache=cache))
    mx.eval(out)
    return out


class Mistral5Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="streamlx-test-m5-")
        _write_checkpoint(cls.dir)
        cls.ref = m5.build(cls.dir)
        mx.eval(cls.ref.parameters())
        # 20 tokens: past the indexer's top-k (8), 80 routes over 16
        # experts (the sorted kernel)
        cls.ids = np.random.default_rng(0).integers(0, 256, 20).tolist()
        cls.want = _run(cls.ref, cls.ids)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_loader_dispatch(self):
        self.assertIs(_checkpoint_loader(self.dir), m5.load_mistral5)

    def test_streamed_bit_for_bit(self):
        model, _tok, pools, _reader = load_streaming_model(
            self.dir, budget_bytes=0, k=2,
            loader=lambda d, **_kw: (m5.build(d), None))
        self.assertEqual(sorted(pools), [1, 2, 4])
        self.assertEqual(pools[1].projs, ("up_proj", "down_proj"))
        self.assertEqual({p.n_slots for p in pools.values()}, {2})
        for name, got in (("2 slots", _run(model, self.ids)),):
            for i, (a, b) in enumerate(zip(got, self.want)):
                self.assertTrue(mx.array_equal(a, b), f"{name}, call {i}")
        resize_pools(pools, sum(p.n_experts * p.expert_bytes
                                for p in pools.values()))
        self.assertTrue(all(p.holds_all() for p in pools.values()))
        for i, (a, b) in enumerate(zip(_run(model, self.ids), self.want)):
            self.assertTrue(mx.array_equal(a, b), f"held, call {i}")

    def test_during_reads(self):
        """A one-token call with streamed experts hands its switch the
        block's mixer and shared expert (pool.during_reads), which the
        switch dispatches once routed, while it reads: every streamed
        layer's call takes it, none is left over, and the outputs are the
        same bits with and without."""
        from unittest.mock import patch

        import streamlx.integrate as integ

        real, handed = integ.mx.async_eval, []

        def spy(*arrays):
            if len(arrays) == 1 and arrays[0].shape == (1, 1, TEXT["hidden_size"]):
                handed.append(arrays[0])
            return real(*arrays)

        steps = 6
        for on in (True, False):
            with self.subTest(during_reads=on), \
                    patch.object(m5, "DURING_READS", on), \
                    patch.object(integ.mx, "async_eval", spy):
                handed.clear()
                model, _tok, pools, _reader = load_streaming_model(
                    self.dir, budget_bytes=0, k=2,
                    loader=lambda d, **_kw: (m5.build(d), None))
                got = _run(model, self.ids, steps)
                for i, (a, b) in enumerate(zip(got, self.want)):
                    self.assertTrue(mx.array_equal(a, b), f"call {i}")
                self.assertTrue(all(p.during_reads is None
                                    for p in pools.values()))
                self.assertEqual(len(handed), steps * len(pools) if on else 0)

    def test_copy_drafts(self):
        """serve's decoding with no draft head: plain steps while experts
        stream; once every expert is held, copies checked in one forward,
        and a cut copy restores the caches (the recurrent states too) and
        runs the kept tokens again. The tokens are plain greedy decoding's."""
        from streamlx.pipeline import PipelinedDecoder
        from streamlx.pipeline_adapters import (
            WholeModelAdapter,
            headless_adapter,
        )

        n = 12
        seq, _ = toy.greedy(self.ref, self.ids, n)
        for held in (False, True):
            with self.subTest(held=held):
                model, _tok, pools, _reader = load_streaming_model(
                    self.dir, budget_bytes=0, k=2,
                    loader=lambda d, **_kw: (m5.build(d), None))
                if held:
                    resize_pools(pools, sum(p.n_experts * p.expert_bytes
                                            for p in pools.values()))
                ad = headless_adapter(model, pools)
                self.assertIsInstance(ad, WholeModelAdapter)
                cache = model.make_cache()
                mx.eval(model(mx.array([self.ids]), cache=cache))
                dec = PipelinedDecoder(ad, pools, cache, k_max=1,
                                       plain_fn=ad.plain)
                # the reply to copy from: copies of it are kept, and some
                # (copied where the prompt's tokens match) are cut
                out = dec.generate(seq[0], None, len(self.ids), n,
                                   context=self.ids + seq)
                self.assertEqual(out, seq[:n])
                self.assertEqual(dec.one_forward, held)
                if held:
                    self.assertGreater(dec.lookup.kept, 0)
                    self.assertGreater(dec.draft_tried, dec.draft_ok)
                else:
                    self.assertEqual(dec.draft_tried, 0)


def _drafts(rng, seq, i: int, n: int, most: int, wrong: float):
    """A step's tokens from seq[i], up to `most` and none past seq[n - 1],
    each draft wrong with probability `wrong`; and how many are kept."""
    vocab = TEXT["vocab_size"]
    toks, a = [seq[i]], None
    for j in range(1, min(int(rng.integers(1, most + 1)), n - i)):
        t = seq[i + j]
        if rng.random() < wrong:
            t = (t + 1 + int(rng.integers(0, vocab - 1))) % vocab
            a = j if a is None else a
        toks.append(t)
    return toks, len(toks) if a is None else a


class Mistral5Pipeline(unittest.TestCase):
    """The MTP head (mistral5_mtp) and the pipeline's split of the blocks
    (Mistral5Adapter), on the toy checkpoint's random head."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="streamlx-test-m5p-")
        _write_checkpoint(cls.dir)
        cls.ref = m5.build(cls.dir)
        mx.eval(cls.ref.parameters())
        cls.ids = np.random.default_rng(0).integers(0, 256, 20).tolist()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def _streamed(self, slots: int):
        model, _tok, pools, _reader = load_streaming_model(
            self.dir, budget_bytes=0, k=slots,
            loader=lambda d, **_kw: (m5.build(d), None))
        return model, pools

    def test_head_from_the_checkpoint(self):
        from streamlx.pipeline_adapters import (
            WholeModelAdapter,
            adapter_for,
            default_draft,
            load_drafter,
        )

        self.assertEqual(default_draft(self.dir), (self.dir, 3))
        head = load_drafter(self.dir, self.ref)
        self.assertIsInstance(head, mt.Mistral5Draft)
        self.assertIsInstance(adapter_for(self.ref, head), m5.Mistral5Adapter)
        self.assertIsInstance(adapter_for(self.ref), WholeModelAdapter)
        stored = {k[len(mt.PREFIX):]: v
                  for k, v in mx.load(os.path.join(self.dir, SHARD)).items()
                  if k.startswith(mt.PREFIX)}
        got = dict(tree_flatten(head.head.parameters()))
        self.assertEqual(sorted(got), sorted(stored))
        for k, v in stored.items():
            self.assertTrue(mx.array_equal(got[k], v), k)
        self.assertEqual(head.head.depth, 3)
        self.assertFalse(any(k.startswith("language_model.mtp")
                             for k, _ in tree_flatten(self.ref.parameters())))

    def test_session_defaults(self):
        """generate and serve should discover the head and tune it without
        flags. Use enough rows and channels for a real ranked projection."""
        from contextlib import closing
        from unittest.mock import patch

        from streamlx.session import load_session

        with tempfile.TemporaryDirectory() as root, \
                patch("mlx_lm.tokenizer_utils.load", return_value=None), \
                patch.dict(os.environ):
            _write_checkpoint(root, vocab_size=8192, hidden_size=128)
            for key in ("STREAMLX_M5_VOCAB", "STREAMLX_M5_LAZY_MIN",
                        "STREAMLX_M5_ADMIT"):
                os.environ.pop(key, None)
            with closing(load_session(root, 0)) as sess:
                self.assertEqual(sess.draft_k, 3)
                self.assertIsInstance(sess.adapter, m5.Mistral5Adapter)
                self.assertTrue(sess.adapter.adaptive_chain)
                self.assertTrue(sess.adapter.admit_drafts)
                self.assertTrue(sess.adapter.full_draft_probe)
                vocab = sess.drafter.vocab
                self.assertIsNotNone(vocab.screen)
                self.assertEqual((vocab.prefix, vocab.limit), (4096, 2048))

            os.environ.update(STREAMLX_M5_VOCAB="0", STREAMLX_M5_LAZY_MIN="0",
                              STREAMLX_M5_ADMIT="0")
            with closing(load_session(root, 0, draft_k=2)) as sess:
                self.assertEqual(sess.draft_k, 2)
                self.assertIsNone(sess.drafter.vocab)
                self.assertFalse(sess.adapter.adaptive_chain)
                self.assertFalse(sess.adapter.admit_drafts)
                self.assertFalse(sess.adapter.full_draft_probe)

    def test_no_draft_head(self):
        from contextlib import closing
        from unittest.mock import patch

        from streamlx.session import load_session

        with patch("mlx_lm.tokenizer_utils.load", return_value=None), \
                patch("streamlx.session.load_drafter") as load, \
                closing(load_session(self.dir, 0, draft_head="none")) as sess:
            load.assert_not_called()
            self.assertIsNone(sess.drafter)
            self.assertIsNone(sess.adapter)
            self.assertEqual(sess.draft_k, 0)

    def test_streams_are_the_forward(self):
        """Pipelined steps (up to four tokens in flight, two or four slots a
        layer, drafts wrong at random and rolled back, the adapter's own
        plain steps between) give each token the logits and the head's
        hidden of the model's own forward, bit for bit."""
        from streamlx.pipeline import PipelinedDecoder

        n = 36
        head = SimpleNamespace()        # forward_taps' rows; no drafts here
        rad = m5.Mistral5Adapter(self.ref, head)
        cache = self.ref.make_cache()
        logits, _rows = rad.forward_taps(mx.array([self.ids]), cache)
        seq, want, taps = [int(greedy(logits[0, -1]).item())], [], []
        for _ in range(n):
            lg, row = rad.forward_taps(mx.array([[seq[-1]]]), cache)
            mx.eval(lg, row)
            want.append(lg[0, -1])
            taps.append(row)
            seq.append(int(greedy(lg[0, -1]).item()))
        from unittest.mock import patch

        for slots, wrong, during in ((2, 0.0, True), (2, 0.4, True),
                                     (4, 0.0, True), (4, 0.4, True),
                                     (2, 0.4, False), (4, 0.0, False)):
            with self.subTest(slots=slots, wrong=wrong, during=during), \
                    patch.object(m5, "DURING_READS", during):
                rng = np.random.default_rng(0)
                m, pools = self._streamed(slots)
                ad = m5.Mistral5Adapter(m, head)
                cache = m.make_cache()
                mx.eval(m(mx.array([self.ids]), cache=cache))
                dec = PipelinedDecoder(ad, pools, cache, k_max=4,
                                       adaptive=False, self_gate=False)
                self.addCleanup(dec.close)
                i = same = rows_same = steps = rolled = 0
                while i < n:
                    if steps % 7 == 6:     # the adapter's own plain step
                        lg, row = ad.plain(seq[i], cache)
                        mx.eval(lg, row)
                        same += bool(mx.array_equal(lg[0, -1], want[i]))
                        rows_same += bool(mx.array_equal(row, taps[i]))
                        i, steps = i + 1, steps + 1
                        continue
                    toks, a = _drafts(rng, seq, i, n, 4, wrong)
                    outs, hid, snaps = dec.step(toks, len(self.ids) + i)
                    for j in range(a):
                        lg = ad.lm.project(hid[j])[0, -1]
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

    def test_head_context_and_chain(self):
        """Committed pairs whose outputs nothing reads (prime_pairs, those
        before a draft's last) put into the head's cache the keys its
        forward would; a draft chains `depth` tokens, each greedy under the
        head, and trims the chain back off its cache."""
        head = mt.Mistral5Draft(self.ref, self.dir)
        rad = m5.Mistral5Adapter(self.ref, head)
        logits, rows = rad.forward_taps(mx.array([self.ids]),
                                        self.ref.make_cache())
        nxt = self.ids[1:] + [int(greedy(logits[0, -1]).item())]
        head.reset()
        head.prime_pairs(rows[:, :14], mx.array([nxt[:14]]))
        drafts, probs = head.draft(
            [(rows[:, i:i + 1], nxt[i]) for i in range(14, 20)], 3)
        kv = head.cache[0].caches
        self.assertEqual([c.offset for c in kv], [20, 20])
        # the head's forward over the same calls, then the chain by hand
        ref = head.head.make_cache()
        for lo, hi in ((0, 14), (14, 19), (19, 20)):
            out = head.head(head._embed(mx.array([nxt[lo:hi]])),
                            rows[:, lo:hi], ref)
        want, conf = [], []
        for j in range(3):
            lg = self.ref.language_model.project(out)[0, -1]
            want.append(int(mx.argmax(lg).item()))
            conf.append(mx.softmax(lg.astype(mx.float32))[want[-1]].item())
            if j < 2:
                out = head.head(head._embed(mx.array([[want[-1]]])), out, ref)
        self.assertEqual(drafts, want)
        np.testing.assert_allclose(probs, conf, rtol=1e-6)
        for c, r in zip(kv, ref[0].caches):
            self.assertEqual(r.offset, 22)
            self.assertTrue(mx.array_equal(c.keys[..., :20, :],
                                           r.keys[..., :20, :]))
            self.assertTrue(mx.array_equal(c.values[..., :20, :],
                                           r.values[..., :20, :]))

    def test_lazy_stops_before_chaining(self):
        from unittest.mock import patch

        with patch.dict(os.environ, STREAMLX_M5_LAZY_MIN="1"):
            head = mt.Mistral5Draft(self.ref, self.dir)
        h = mx.zeros((1, 1, TEXT["hidden_size"]), mx.bfloat16)
        d1, p1 = head.draft([(h, 2)], 2)
        self.assertEqual(len(d1), 1)
        self.assertEqual(head.proposed, 1)
        self.assertEqual([c.offset for c in head.cache[0].caches], [1, 1])
        head.reset()
        head.lazy_min = 0.000001
        d2, p2 = head.draft([(h, 2)], 2)
        self.assertEqual((d1, p1), (d2[:1], p2[:1]))
        self.assertEqual(head.proposed, 2)
        self.assertEqual([c.offset for c in head.cache[0].caches], [1, 1])
        head.draft([(h, 3), (h, 4)], 2)
        self.assertEqual([c.offset for c in head.cache[0].caches], [3, 3])

    def test_vocab_matches_selected_logits(self):
        lm = self.ref.language_model
        vocab = mt.DraftVocabulary(lm, 32)
        h = lm.model.embed_tokens(mx.array([[10]]))
        full = lm.project(h)
        scores, ids = vocab.project(h)
        self.assertIsNone(ids)
        self.assertTrue(mx.array_equal(scores, full[..., :32]))
        vocab.recent.extend([240, 2, 198, 198, 240])
        scores, ids = vocab.project(h)
        self.assertEqual(ids.tolist(), list(range(32)) + [198, 240])
        self.assertTrue(mx.array_equal(scores, full[..., ids]))

    def test_ranked_projection_rescores_original_weights(self):
        # A token beyond the prefix can win on its own without any
        # appearances in the prompt. Tie order is by vocabulary ID.
        for quantized in (False, True):
            layer = nn.Linear(128, 8192, bias=False)
            layer.weight = mx.zeros((8192, 128))
            layer.weight[8000:8002] = 1
            if quantized:
                layer = nn.QuantizedLinear.from_linear(layer, bits=8)
            lm = SimpleNamespace(lm_head=layer, args=self.ref.language_model.args)
            vocab = mt.DraftVocabulary(lm, 2048, ranked=True)
            h = mx.ones((1, 1, 128))
            scores, ids = vocab.project(h)
            self.assertEqual(len(set(ids.tolist())), 4096 + 2048)
            self.assertEqual(ids[:4096].tolist(), list(range(4096)))
            self.assertEqual(ids.tolist(), sorted(ids.tolist()))
            self.assertEqual(ids[mx.argmax(scores)].item(), 8000)
            self.assertTrue(mx.array_equal(scores, layer(h)[..., ids]))
            self.assertLess(sum(p.nbytes for p in vocab.screen), layer.weight.nbytes)

    def test_auto_fallback_and_chain_cache(self):
        from unittest.mock import patch

        with patch.dict(os.environ, STREAMLX_M5_VOCAB="auto",
                        STREAMLX_M5_LAZY_MIN="auto"):
            head = mt.Mistral5Draft(self.ref, self.dir)
        self.assertIsNone(head.vocab)  # small head, no compression
        ad = m5.Mistral5Adapter(self.ref, head)
        self.assertTrue(ad.adaptive_chain and ad.full_draft_probe)
        h = mx.zeros((1, 1, TEXT["hidden_size"]), mx.bfloat16)
        for i, extend in enumerate((False, True, False)):
            drafts, _ = ad.draft([(h, i)], 2, extend=lambda p: extend)
            self.assertEqual(len(drafts), 1 + extend)
            self.assertEqual([c.offset for c in head.cache[0].caches],
                             [i + 1, i + 1])

    def test_auto_chain_in_decoder(self):
        from unittest.mock import patch
        from streamlx.pipeline import PipelinedDecoder

        model, pools = self._streamed(2)
        with patch.dict(os.environ, STREAMLX_M5_LAZY_MIN="auto",
                        STREAMLX_M5_ADMIT="1"):
            head = mt.Mistral5Draft(model, self.dir)
        ad = m5.Mistral5Adapter(model, head)
        head.reset()
        cache = model.make_cache()
        seq, _ = toy.greedy(self.ref, self.ids, 18)
        lg, rows = ad.forward_taps(mx.array([self.ids]), cache)
        mx.eval(lg, rows)
        ad.prime_pairs(rows[:, :-1], mx.array([self.ids[1:]]))
        dec = PipelinedDecoder(ad, pools, cache, k_max=3, plain_fn=ad.plain,
                               self_gate=False, lookup=0)
        self.addCleanup(dec.close)
        self.assertTrue(dec.gate.full_draft_probe)
        with patch.object(dec.k_ctrl, "extend_chain",
                          side_effect=[False, True] * 10) as extend:
            got = dec.generate(seq[0], rows[:, -1:], len(self.ids), 18)
        self.assertEqual(got, seq[:18])
        self.assertEqual(extend.call_count, dec.steps)
        self.assertEqual(head.proposed, dec.steps + dec.steps // 2)
        self.assertGreater(dec.k_ctrl.draft_cost, 0)
        self.assertEqual(sum(dec.k_ctrl.second_n), dec.steps // 2)

    def test_chain_marginal_cost_and_exploration(self):
        from streamlx.pipeline import AdaptiveK

        ctrl = AdaptiveK()
        self.assertTrue(ctrl.extend_chain(0.01))
        for _ in range(6):
            ctrl.learn_time(2, 0.18)
            ctrl.learn_time(3, 0.24)
        ctrl.learn_chain([.9, .8], .01)
        self.assertFalse(ctrl.extend_chain(.1))
        self.assertTrue(ctrl.extend_chain(.9))
        ctrl.draft_cost = .04
        self.assertFalse(ctrl.extend_chain(.9))
        ctrl.t_clock += ctrl.explore_every + 1
        self.assertTrue(ctrl.extend_chain(.1))
        ctrl.reset_times()
        self.assertEqual(ctrl.draft_cost, 0)

    def test_full_draft_probe_recovers_after_slow_start(self):
        from streamlx.pipeline import SelfGate

        for full in (False, True):
            gate = SelfGate(True)
            gate.full_draft_probe = full
            for _ in range(27):
                gate.account(.14, 1)
            self.assertTrue(gate.drafting)
            gate.account(.2, 1)  # settle
            for _ in range(8):
                gate.account(.185, 1)
            self.assertEqual(gate.drafting, full)
            for _ in range(16):
                gate.account(.18, 2)
            self.assertEqual(gate.decisions[-1][-1], "on" if full else "off")

    def test_admission_cost(self):
        from streamlx.pipeline import AdaptiveK

        k = AdaptiveK()
        self.assertFalse(k.prefer_plain([0.1]))
        k.t_step = {1: .12, 2: .18, 3: .25}
        k.t_n = {1: 5, 2: 5, 3: 5}
        self.assertTrue(k.prefer_plain([.25]))
        self.assertFalse(k.prefer_plain([.8]))
        self.assertFalse(k.prefer_plain([.8, .8]))
        self.assertTrue(k.prefer_plain([.4, .4]))
        k.t_step[1] = .17
        self.assertFalse(k.prefer_plain([.25]))

    def test_experiments_keep_greedy_and_context(self):
        from unittest.mock import patch
        from streamlx.pipeline import PipelinedDecoder

        seq, _ = toy.greedy(self.ref, self.ids, 18)
        m, pools = self._streamed(2)
        with patch.dict(os.environ, STREAMLX_M5_VOCAB="32",
                        STREAMLX_M5_LAZY_MIN="1", STREAMLX_M5_ADMIT="1"):
            head = mt.Mistral5Draft(m, self.dir)
        ad = m5.Mistral5Adapter(m, head)
        ad.reset_drafter()
        cache = m.make_cache()
        logits, rows = ad.forward_taps(mx.array([self.ids]), cache)
        mx.eval(logits, rows)
        ad.prime_pairs(rows[:, :-1], mx.array([self.ids[1:]]))
        dec = PipelinedDecoder(ad, pools, cache, k_max=3, plain_fn=ad.plain,
                               self_gate=False, lookup=0)
        self.addCleanup(dec.close)
        decisions = iter([True, False] * 12)
        with patch.object(dec.k_ctrl, "prefer_plain",
                          side_effect=lambda _: next(decisions)):
            got = dec.generate(seq[0], rows[:, -1:], len(self.ids), 18)
        self.assertEqual(got, seq[:18])
        self.assertGreater(dec.draft_tried, 0)
        self.assertGreater(dec.skipped_drafts, 0)
        self.assertEqual(dec.skipped_drafts, dec.plain_steps)
        self.assertEqual(dec.draft_tried + dec.skipped_drafts, head.proposed)
        committed = list(head.vocab.recent)
        self.assertEqual(committed, (self.ids[1:] + got)[:len(committed)])
        self.assertEqual([c.offset for c in head.cache[0].caches],
                         [len(committed)] * 2)
        head.reset()
        self.assertFalse(head.vocab.recent)

    def test_admission_after_exploring_with_gate_disabled(self):
        from unittest.mock import patch
        from streamlx.pipeline import PipelinedDecoder

        m, pools = self._streamed(2)
        with patch.dict(os.environ, STREAMLX_M5_ADMIT="1"):
            head = mt.Mistral5Draft(m, self.dir)
        ad = m5.Mistral5Adapter(m, head)
        ad.reset_drafter()
        cache = m.make_cache()
        logits, rows = ad.forward_taps(mx.array([self.ids]), cache)
        mx.eval(logits, rows)
        dec = PipelinedDecoder(ad, pools, cache, k_max=3, plain_fn=ad.plain,
                               self_gate=False, lookup=0)
        self.addCleanup(dec.close)
        pairs = [(rows[:, -1:], 2)]
        with patch.object(dec.k_ctrl, "choose_k",
                          side_effect=[(3, True), (2, False)]):
            dec._draft_for(pairs, 2)
            self.assertTrue(dec.gate.explore)
            dec._draft_for(pairs, 2)
            self.assertFalse(dec.gate.explore)

    def test_decode_with_the_head(self):
        """Greedy decoding through the pipeline with the head drafting every
        step (its random weights draft wrong most of the time): greedy's
        tokens."""
        from streamlx.pipeline import PipelinedDecoder
        from streamlx.pipeline_adapters import adapter_for, load_drafter

        n = 24
        seq, _ = toy.greedy(self.ref, self.ids, n)
        m, pools = self._streamed(2)
        ad = adapter_for(m, load_drafter(self.dir, m))
        ad.reset_drafter()
        cache = m.make_cache()
        logits, rows = ad.forward_taps(mx.array([self.ids]), cache)
        mx.eval(logits, rows)
        ad.prime_pairs(rows[:, :-1], mx.array([self.ids[1:]]))
        dec = PipelinedDecoder(ad, pools, cache, k_max=3, plain_fn=ad.plain,
                               self_gate=False, lookup=0)
        self.addCleanup(dec.close)
        self.assertEqual(dec.generate(seq[0], rows[:, -1:], len(self.ids), n),
                         seq[:n])
        self.assertGreater(dec.draft_tried, 0)


def _attention_reference(att, x):
    """The sparse attention row by row: each query over the index_topk keys
    at or before it its indexer scores highest by relu(q.k) weighted a head
    (all of them while there are at most index_topk), a softmax over those
    alone."""
    ix = att.indexer
    b, t, _ = x.shape
    q, k, v = mx.split(att.qkv_proj(x), [att.n_q, att.n_q + att.n_k], -1)
    q = q.reshape(t, att.heads, att.dim)
    k, v = k.reshape(t, att.dim), v.reshape(t, att.vdim)      # one KV head
    iq = ix.wq_b(ix.q_input_norm(x)).reshape(t, ix.heads, ix.dim)
    ik = ix.k_norm(ix.wk(x)).reshape(t, ix.dim)
    iw = ix.weights_proj(x).reshape(t, ix.heads)
    rows = []
    for i in range(t):
        keep = np.arange(i + 1)
        if i + 1 > ix.topk:
            sc = (mx.maximum(iq[i] @ ik[:i + 1].T, 0) * iw[i, :, None]).sum(0)
            keep = np.argsort(-np.array(sc))[:ix.topk]
            # (keys tied across the cut: either is the top k; not compared)
            cut = np.sort(np.array(sc))[::-1][ix.topk - 1:ix.topk + 1]
            assert cut[0] - cut[1] > 1e-4, f"row {i}: keys tied at the cut"
        keep = mx.array(keep)
        p = mx.softmax((q[i] @ k[keep].T) * att.scale, axis=-1)
        rows.append((p @ v[keep]).reshape(-1))
    return att.o_proj(mx.stack(rows)[None])


class SparseAttention(unittest.TestCase):
    """The indexer's keys and the attention over them (float32): one call,
    two (the second's rows offset), and a token at a time (the decode
    path's gather) all give the row-by-row reference; the whole model gives
    the same logits whichever way its prompt is fed. Eight indexer heads: a
    key scores exactly 0 only when every head's q.k is negative, and keys
    tied at the cut are either the top k."""

    def setUp(self):
        mx.random.seed(2)
        self.args = m5.ModelArgs.from_dict({**TEXT, "index_n_heads": 8})
        self.ids = np.random.default_rng(1).integers(0, 256, 20).tolist()

    @staticmethod
    def _calls(fn, n, splits):
        """fn over [0, n) in the calls `splits` cut it into, concatenated."""
        cuts = [0, *splits, n]
        return mx.concatenate([fn(i, j) for i, j in zip(cuts, cuts[1:])], 1)

    def test_attention(self):
        from mlx_lm.models.cache import CacheList, KVCache

        att = m5.Attention(self.args)
        x = mx.random.normal((1, 20, self.args.hidden_size))
        want = _attention_reference(att, x)
        for splits in ([], [13], list(range(1, 20))):
            with self.subTest(calls=len(splits) + 1):
                cache = CacheList(KVCache(), KVCache())
                got = self._calls(
                    lambda i, j: att(x[:, i:j], mask="causal", cache=cache),
                    20, splits)
                self.assertLess(mx.abs(got - want).max().item(), 1e-4)

    def test_model(self):
        model = m5.Mistral5Text(self.args)
        ids = mx.array([self.ids])
        want = model(ids, cache=model.make_cache())
        for splits in ([13], [5, 9, 16], list(range(1, 20))):
            with self.subTest(calls=len(splits) + 1):
                cache = model.make_cache()
                got = self._calls(lambda i, j: model(ids[:, i:j], cache=cache),
                                  20, splits)
                self.assertLess(mx.abs(got - want).max().item(), 1e-3)


def _reference(q, k, v, g, beta):
    """The DeltaProduct token by token: decay, r normalized updates, read."""
    b, t, h, r, dk = k.shape
    s = mx.zeros((b, h, v.shape[-1], dk))
    q = q / mx.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) * dk**-0.5
    k = k / mx.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    ys = []
    for i in range(t):
        s = s * g[:, i, :, None, None]
        for j in range(r):
            kj = k[:, i, :, j]
            read = (s * kj[:, :, None]).sum(-1)
            d = beta[:, i, :, j, None] * (v[:, i, :, j] - read)
            s = s + d[..., None] * kj[:, :, None]
        ys.append((s * q[:, i, :, None]).sum(-1))
    return mx.stack(ys, axis=1), s


class DeltaProduct(unittest.TestCase):
    def test_matches_token_by_token(self):
        mx.random.seed(1)
        b, t, h, r, dk, dv = 1, 7, 2, 3, 32, 16
        q = mx.random.normal((b, t, h, dk))
        k = mx.random.normal((b, t, h, r, dk))
        v = mx.random.normal((b, t, h, r, dv))
        g = mx.random.uniform(0.5, 1.0, (b, t, h))
        beta = mx.random.uniform(0.0, 1.0, (b, t, h, r))
        y, s = m5._delta_product(q, k, v, g, beta, None)
        y_ref, s_ref = _reference(q, k, v, g, beta)
        self.assertLess(mx.abs(y - y_ref).max().item(), 1e-4)
        self.assertLess(mx.abs(s - s_ref).max().item(), 1e-4)
        # the state carries over: two calls equal one
        y1, s1 = m5._delta_product(q[:, :4], k[:, :4], v[:, :4], g[:, :4],
                                   beta[:, :4], None)
        y2, s2 = m5._delta_product(q[:, 4:], k[:, 4:], v[:, 4:], g[:, 4:],
                                   beta[:, 4:], s1)
        self.assertLess(mx.abs(mx.concatenate([y1, y2], 1) - y).max().item(),
                        1e-5)
        self.assertLess(mx.abs(s2 - s).max().item(), 1e-5)

    def test_conv_window_holds_no_chunk(self):
        """The conv window kept for the next call is three rows of its own. A
        slice would share, and keep alive, the whole call's conv input: on the
        real model 3.6 GiB over 32 layers after a 3,604-token chunk."""
        from mlx_lm.models.cache import ArraysCache

        mx.random.seed(2)
        layer = m5.GDPAttention(m5.ModelArgs.from_dict(TEXT))
        x = mx.random.normal((1, 1024, TEXT["hidden_size"]))
        mx.eval(layer.parameters(), x)
        gc.collect()
        mx.clear_cache()
        base = mx.get_active_memory()
        cache = ArraysCache(size=2)
        y = layer(x, cache=cache)
        mx.eval(y, cache.state)
        del y
        gc.collect()
        mx.clear_cache()
        conv_input = (x.shape[1] + layer.kernel - 1) * layer.n_conv * 4
        self.assertLess(mx.get_active_memory() - base, conv_input // 4)


if __name__ == "__main__":
    unittest.main()
