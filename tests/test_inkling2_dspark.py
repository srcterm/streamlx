"""Inkling 2 draft head caches (_GlobalCtx, _LocalCtx) and Inkling2Draft:
preallocated KV updates, ring-buffer masking across all fill/wrap regimes,
local-layer prefill skip, and reference-cycle freedom."""
import gc
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

import toy  # noqa: F401  (device setup)
from streamlx.inkling2_dspark import (
    Inkling2Draft,
    _GlobalCtx,
    _Head,
    _LocalCtx,
)


class DraftCaches(unittest.TestCase):
    def test_global_ctx_matches_concat(self):
        B, H, D = 8, 2, 16
        k_all = mx.random.normal((1, H, 600, D), key=mx.random.key(0)).astype(mx.bfloat16)
        v_all = mx.random.normal((1, H, 600, D), key=mx.random.key(1)).astype(mx.bfloat16)
        kb = mx.random.normal((1, H, B, D), key=mx.random.key(2)).astype(mx.bfloat16)
        vb = mx.random.normal((1, H, B, D), key=mx.random.key(3)).astype(mx.bfloat16)
        mx.eval(k_all, v_all, kb, vb)

        ctx = _GlobalCtx(B)
        # Multi-chunk growth across 256-step boundary + interleaved attend_kv
        for a, b in ((0, 100), (100, 310), (310, 520), (520, 600)):
            ctx.append(k_all[:, :, a:b], v_all[:, :, a:b], reserve_total=b - a)
            ka, va = ctx.attend_kv(kb, vb)
            mx.eval(ka, va)
            ref_k = mx.concatenate([k_all[:, :, :b], kb], axis=2)
            ref_v = mx.concatenate([v_all[:, :, :b], vb], axis=2)
            self.assertEqual(ctx.offset, b)
            self.assertTrue(mx.array_equal(ka, ref_k))
            self.assertTrue(mx.array_equal(va, ref_v))

    def test_local_ctx_sdpa_matches_chronological(self):
        W, B, H, D = 23, 8, 2, 16
        k_all = mx.random.normal((1, H, 120, D), key=mx.random.key(10)).astype(mx.bfloat16)
        v_all = mx.random.normal((1, H, 120, D), key=mx.random.key(11)).astype(mx.bfloat16)
        q = mx.random.normal((1, H, B, D), key=mx.random.key(12)).astype(mx.bfloat16)
        kb = mx.random.normal((1, H, B, D), key=mx.random.key(13)).astype(mx.bfloat16)
        vb = mx.random.normal((1, H, B, D), key=mx.random.key(14)).astype(mx.bfloat16)
        mx.eval(k_all, v_all, q, kb, vb)

        ctx = _LocalCtx(W, B)
        # Exercise: filling (10), near-full (10 -> 20, n+B > W), crossing full (7 -> 27),
        # single-step wraps (1, 1, 3, 5), and full-chunk overwrite (>= W: 40)
        steps = [10, 10, 7, 1, 1, 3, 5, 19, 40, 2, 4]
        p = 0
        for L in steps:
            ctx.append(k_all[:, :, p:p + L], v_all[:, :, p:p + L])
            p += L
            kr, vr = ctx.attend_kv(kb, vb)
            mr = ctx.mask(p, B)
            out = mx.fast.scaled_dot_product_attention(
                q, kr, vr, scale=D ** -0.5, mask=mr)

            n = min(p, W)
            k_ref = mx.concatenate([k_all[:, :, p - n:p], kb], axis=2)
            v_ref = mx.concatenate([v_all[:, :, p - n:p], vb], axis=2)
            m_ref = None
            if n + B > W:
                kpos = mx.arange(p - n, p + B)
                m_ref = (mx.arange(p, p + B)[:, None] - kpos[None]) < W
            want = mx.fast.scaled_dot_product_attention(
                q, k_ref, v_ref, scale=D ** -0.5, mask=m_ref)
            mx.eval(out, want)
            diff = float(mx.max(mx.abs(out.astype(mx.float32)
                                       - want.astype(mx.float32))).item())
            self.assertLessEqual(diff, 1e-2, f"p={p}, L={L}")


class SyntheticDraftHead(unittest.TestCase):
    def test_prime_local_skip_draft_and_gc(self):
        cfg = {
            "hidden_size": 64, "num_hidden_layers": 3,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "intermediate_size": 128, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "local_layer_ids": [0, 2],
            "sliding_window_size": 16, "block_size": 4, "markov_rank": 8,
            "markov_head_type": "rnn_hidden", "target_layer_ids": [0, 1],
        }
        vocab = 128
        head = _Head(cfg, vocab)
        mx.eval(head.parameters())

        class FakeModel:
            def __init__(self):
                self.args = SimpleNamespace(
                    text=SimpleNamespace(final_logit_softcapping=30.0,
                                         unpadded_vocab_size=vocab))
                emb = nn.Embedding(vocab, cfg["hidden_size"])
                self.lm_head = nn.QuantizedLinear.from_linear(
                    nn.Linear(cfg["hidden_size"], vocab, bias=False),
                    group_size=64, bits=4)
                mx.eval(emb.parameters(), self.lm_head.parameters())
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(embed=emb))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text(json.dumps({"mtp_config": cfg}))
            from mlx.utils import tree_flatten
            mx.save_safetensors(str(root / "mtp.safetensors"),
                                dict(tree_flatten(head.parameters())))
            m = FakeModel()
            drafter = Inkling2Draft(m, d, bits=None)
            self.assertTrue(drafter._quantized)
            # Chunk longer than local window (16 + 3 = 19)
            taps = mx.random.normal((1, 40, 2 * cfg["hidden_size"]),
                                    key=mx.random.key(0)).astype(mx.bfloat16)
            step = mx.random.normal((1, 1, 2 * cfg["hidden_size"]),
                                    key=mx.random.key(1)).astype(mx.bfloat16)
            mx.eval(taps, step)
            drafter.prime_pairs(taps)
            self.assertEqual(drafter.n, 40)
            self.assertEqual(drafter.ctx[0].n, drafter.window)
            self.assertEqual(drafter.ctx[1].offset, 40)
            toks, probs = drafter.draft([(step, 5)], depth=3)
            self.assertEqual(len(toks), 3)
            self.assertEqual(len(probs), 3)
            self.assertEqual(drafter.n, 41)
            self.assertEqual(drafter.ctx[1].offset, 41)

            # Verify no reference cycle holds drafter alive
            ref = weakref.ref(drafter)
            gc.disable()
            try:
                del drafter
                self.assertIsNone(ref())
            finally:
                gc.enable()


if __name__ == "__main__":
    unittest.main()
