"""Streaming a checkpoint gives the stock model's logits, whichever of the
file names mlx-lm writes it is saved under."""
import unittest
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

import toy
from streamlx.integrate import install_streaming
from streamlx.stindex import SafetensorsIndex


class CheckpointFiles(unittest.TestCase):
    def test_sharded_and_single_file(self):
        # mlx-lm saves a small model as one model.safetensors
        for name in (toy.SHARDED, "model.safetensors"):
            with self.subTest(file=name):
                ck = toy.Checkpoint(name)
                self.addCleanup(ck.close)
                stock, _ = load_model(Path(ck.dir))       # mlx-lm's loader
                self.assertTrue(SafetensorsIndex(ck.dir).tensors)
                m, _ = load_model(Path(ck.dir), lazy=True)
                pools, _ = install_streaming(m, ck.dir, 8)
                self.assertEqual(len(pools), toy.ARGS["num_hidden_layers"])
                ids = toy.prompt()
                ca, cb = make_prompt_cache(stock), make_prompt_cache(m)
                a = stock(mx.array([ids]), cache=ca)
                b = m(mx.array([ids]), cache=cb)
                for _ in range(33):        # the prefill, then decode steps
                    mx.eval(a, b)
                    self.assertTrue(bool(mx.array_equal(a[0, -1], b[0, -1])))
                    t = mx.argmax(a[0, -1]).reshape(1, 1)
                    a, b = stock(t, cache=ca), m(t, cache=cb)

    def test_no_checkpoint(self):
        ck = toy.Checkpoint("weights.safetensors")        # not a name it reads
        self.addCleanup(ck.close)
        with self.assertRaises(FileNotFoundError):
            SafetensorsIndex(ck.dir)

    def test_glob_metacharacters_and_preindex_variants(self):
        import json
        import shutil
        import struct
        import tempfile

        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        with tempfile.TemporaryDirectory(prefix="streamlx-glob-") as tmp:
            bracket_dir = Path(tmp) / "ckpt[0]"
            shutil.copytree(ck.dir, bracket_dir)
            idx = SafetensorsIndex(str(bracket_dir))
            t0 = idx.switch_triples(0)
            self.assertEqual(set(t0), {"gate_proj", "up_proj", "down_proj"})

            # Synthetic header covering switch_mlp, DeepSeek experts, fused
            # inkling2, source modelopt w13/w2, and mtp.0 non-trunk tag
            hdr = {}
            off = 0
            def add(name, dtype, shape, nbytes):
                nonlocal off
                hdr[name] = {"dtype": dtype, "shape": shape,
                             "data_offsets": [off, off + nbytes]}
                off += nbytes

            for p in ("w1", "w3", "w2"):
                add(f"model.layers.0.ffn.experts.{p}.weight", "U32", [4, 8, 2], 256)
                add(f"model.layers.0.ffn.experts.{p}.scales", "BF16", [4, 8, 1], 64)
            for p in ("w1", "w3", "w2"):
                add(f"language_model.mtp.0.ffn.experts.{p}.weight", "U32", [4, 8, 2], 256)
                add(f"language_model.mtp.0.ffn.experts.{p}.scales", "BF16", [4, 8, 1], 64)
            for p in ("gate_up_proj", "down_proj"):
                add(f"model.language_model.layers.1.mlp.experts.{p}.weight", "U32", [4, 8, 2], 256)
                add(f"model.language_model.layers.1.mlp.experts.{p}.scales", "BF16", [4, 8, 1], 64)
            for p in ("w13", "w2"):
                add(f"model.llm.layers.2.mlp.experts.{p}_weight", "U8", [4, 8, 8], 256)
                add(f"model.llm.layers.2.mlp.experts.{p}_weight_scale", "F8_E4M3", [4, 8, 1], 32)
                add(f"model.llm.layers.2.mlp.experts.{p}_weight_amax", "F32", [4], 16)
            for p in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.language_model.layers.3.mlp.switch_mlp.{p}"
                add(key + ".weight", "U32", [4, 8, 4], 512)
                add(key + ".scales", "BF16", [4, 8, 1], 64)
            syn_dir = Path(tmp) / "syn[1]"
            syn_dir.mkdir()
            # The quantization table can use the other wrapper order.
            (syn_dir / "config.json").write_text(json.dumps({"quantization": {
                "language_model.model.layers.3.mlp.switch_mlp.up_proj":
                    {"bits": 4, "group_size": 32}}}))
            raw = json.dumps(hdr).encode()
            with open(syn_dir / "model.safetensors", "wb") as f:
                f.write(struct.pack("<Q", len(raw)))
                f.write(raw)
                f.write(b"\x00" * off)
            sidx = SafetensorsIndex(str(syn_dir))
            self.assertEqual(set(sidx.switch_triples(0)),
                             {"gate_proj", "up_proj", "down_proj"})
            self.assertEqual(set(sidx.switch_triples(0, tag="mtp.0")),
                             {"gate_proj", "up_proj", "down_proj"})
            self.assertNotEqual(
                sidx.switch_triples(0)["gate_proj"]["weight"].name,
                sidx.switch_triples(0, tag="mtp.0")["gate_proj"]["weight"].name)
            self.assertEqual(set(sidx.switch_triples(1)),
                             {"gate_up_proj", "down_proj"})
            l2 = sidx.switch_triples(2)
            self.assertEqual(set(l2), {"gate_up_proj", "down_proj"})
            self.assertTrue(l2["gate_up_proj"]["global_scale"].derived)
            self.assertEqual(l2["gate_up_proj"]["weight"].dtype, "U32")
            self.assertEqual(l2["gate_up_proj"]["scales"].dtype, "U8")
            self.assertEqual(sidx.quant_params(sidx.switch_triples(3)["up_proj"]),
                             (32, 8, 4, 32, "affine"))

    def test_vlm_export_shim_needs_a_readable_index(self):
        """No index is a single-file checkpoint (None, as is a native
        export's index); an index that cannot be read raises at once instead
        of failing later inside mlx-lm's load."""
        import json
        import tempfile

        from streamlx.integrate import _vlm_export_shim

        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(_vlm_export_shim(d))
            idx = Path(d) / "model.safetensors.index.json"
            idx.write_text(json.dumps(
                {"weight_map": {"model.norm.weight": "a.safetensors"}}))
            self.assertIsNone(_vlm_export_shim(d))
            idx.write_text("{")
            with self.assertRaises(ValueError):
                _vlm_export_shim(d)
            idx.write_text(json.dumps({"metadata": {"total_size": 0}}))
            with self.assertRaises(KeyError):
                _vlm_export_shim(d)

    def test_cached_config_and_weight_map_invalidate_on_change(self):
        import json
        import os
        import tempfile

        from streamlx.stindex import _load_json, read_config, read_weight_map

        with tempfile.TemporaryDirectory(prefix="streamlx-cfg-") as tmp:
            root = Path(tmp)
            cfg_p = root / "config.json"
            idx_p = root / "model.safetensors.index.json"
            cfg_p.write_text(json.dumps({
                "num_experts_per_tok": 4,
                "text_config": {"rope_parameters": {"rope_type": "default"}},
            }))
            idx_p.write_text(json.dumps({"weight_map": {"k1": "s1"}}))
            c1 = read_config(root)
            hits0 = _load_json.cache_info().hits
            c2 = read_config(root)
            self.assertGreater(_load_json.cache_info().hits, hits0)
            self.assertEqual(c1["num_experts_per_tok"], 4)
            # Mutating returned config/nested dicts or weight_map must not
            # poison subsequent cached reads (e.g. qwen4_exp TextConfig).
            c1["num_experts_per_tok"] = 99
            c1["text_config"]["rope_parameters"].pop("rope_type")
            self.assertEqual(c2["num_experts_per_tok"], 4)
            self.assertEqual(
                read_config(root)["text_config"]["rope_parameters"]["rope_type"],
                "default")
            wm1 = read_weight_map(root)
            self.assertEqual(wm1, {"k1": "s1"})
            wm1["k1"] = "poison"
            self.assertEqual(read_weight_map(root), {"k1": "s1"})

            # Atomic replace preserving exact byte size and mtime_ns must still
            # invalidate both config and weight-map caches.
            st_cfg = cfg_p.stat()
            tmp_cfg = root / "config.json.tmp"
            tmp_cfg.write_text(json.dumps({
                "num_experts_per_tok": 8,
                "text_config": {"rope_parameters": {"rope_type": "default"}},
            }))
            os.utime(tmp_cfg, ns=(st_cfg.st_atime_ns, st_cfg.st_mtime_ns))
            os.replace(tmp_cfg, cfg_p)
            self.assertEqual(cfg_p.stat().st_size, st_cfg.st_size)
            self.assertEqual(cfg_p.stat().st_mtime_ns, st_cfg.st_mtime_ns)
            self.assertEqual(read_config(root)["num_experts_per_tok"], 8)

            st_idx = idx_p.stat()
            tmp_idx = root / "index.json.tmp"
            tmp_idx.write_text(json.dumps({"weight_map": {"k1": "s2"}}))
            os.utime(tmp_idx, ns=(st_idx.st_atime_ns, st_idx.st_mtime_ns))
            os.replace(tmp_idx, idx_p)
            self.assertEqual(idx_p.stat().st_size, st_idx.st_size)
            self.assertEqual(idx_p.stat().st_mtime_ns, st_idx.st_mtime_ns)
            self.assertEqual(read_weight_map(root), {"k1": "s2"})


if __name__ == "__main__":
    unittest.main()
