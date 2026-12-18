"""Mistral 5 (streamlx.mistral5): a tiny random checkpoint in the layout of
the Hub's exports (mxfp4 experts with no gate, an 8-bit embedding and head,
everything under `language_model.`, an MTP head and a vision encoder left
on disk) built by the port's loader. Streamed, it gives the resident
model's logits bit for bit: a prompt past the indexer's top-k on the sorted
kernel, decode steps, two slots a layer and every expert held; drafts by
copy give greedy decoding's tokens. The sparse attention matches a
row-by-row reference however its rows are split into calls, and the
DeltaProduct on mlx-lm's gated-delta kernel (ops on the CPU) a
token-by-token one; the conv window it keeps holds none of the call's
input."""
import gc
import json
import os
import shutil
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import toy
from streamlx import mistral5 as m5
from streamlx.integrate import (
    _checkpoint_loader,
    load_streaming_model,
    resize_pools,
)

TEXT = dict(model_type="mistral_large5", vocab_size=256, hidden_size=64,
            intermediate_size=128, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32,
            hybrid_layer_pattern="M-*EMEM*E",
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=16,
            n_routed_experts=16, num_experts_per_tok=4,
            moe_intermediate_size=64, moe_latent_size=32,
            index_topk=8, index_n_heads=2, index_head_dim=32)
MXFP4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
AFFINE8 = {"group_size": 64, "bits": 8, "mode": "affine"}
FP32 = ("A_log", "dt_bias", "_logit", "router_biases")


def _write_checkpoint(root: str, seed: int = 0) -> None:
    mx.random.seed(seed)
    m = m5.Mistral5Text(m5.ModelArgs.from_dict(TEXT))
    m.set_dtype(mx.bfloat16)
    params = dict(tree_flatten(m.parameters()))
    for k, v in params.items():
        if k.endswith(FP32):
            params[k] = 0.5 * mx.random.normal(v.shape)
        elif k.endswith("weight") and v.ndim == 1:      # norms off one
            params[k] = (1 + 0.1 * mx.random.normal(v.shape)).astype(v.dtype)
    m.update(tree_unflatten(list(params.items())))
    table = {}

    def pred(path, _module):
        if path.endswith(("switch_mlp.w1", "switch_mlp.w2")):
            table[path] = MXFP4
            return MXFP4
        return path.endswith(("embed_tokens", "lm_head")) and AFFINE8

    nn.quantize(m, class_predicate=pred)
    weights = dict(tree_flatten(m.parameters()))
    # what the loader must leave on disk
    weights["language_model.mtp.norm.weight"] = mx.ones((64,))
    weights["vision_tower.ln_pre.weight"] = mx.ones((32,))
    mx.save_safetensors(os.path.join(root, "model-00001-of-00001.safetensors"),
                        weights, metadata={"format": "mlx"})
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"model_type": "mistral_large5", "eos_token_id": 2,
                   "text_config": TEXT,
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
