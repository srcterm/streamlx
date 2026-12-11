"""Qwen4 (qwen4_moe) checkpoints through the Qwen3.8 loader: the loader and
draft-head dispatch, the tokenizer directory and the stop tokens. Files only:
no model is built."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS_VLM = importlib.util.find_spec("mlx_vlm") is not None


def _write(root: Path, name: str, obj) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@unittest.skipUnless(HAS_VLM, "needs mlx-vlm")
class Qwen4Checkpoint(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write(self.root, "config.json", {
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text",
                            "eos_token_id": 248044}})
        _write(self.root, "model.safetensors.index.json", {"weight_map": {
            "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight":
                "model-00001.safetensors",
            "mtp.layers.0.mlp.switch_mlp.up_proj.weight":
                "model-00001.safetensors"}})

    def tearDown(self):
        self._tmp.cleanup()

    def test_loader_and_draft_head(self):
        from streamlx.integrate import _checkpoint_loader
        from streamlx.pipeline_adapters import default_draft
        from streamlx.qwen4_exp import load_qwen4_exp

        if importlib.util.find_spec("mlx_vlm.models.qwen4_moe") is None:
            with self.assertRaisesRegex(ImportError, "0.8.3"):
                _checkpoint_loader(str(self.root))
        else:
            self.assertIs(_checkpoint_loader(str(self.root)), load_qwen4_exp)
        with mock.patch("streamlx.integrate.importlib.util.find_spec",
                        return_value=None):
            with self.assertRaisesRegex(ImportError, "0.8.3"):
                _checkpoint_loader(str(self.root))
        self.assertEqual(default_draft(str(self.root)), (str(self.root), 3))
        self.assertEqual(default_draft(str(self.root), "none"), (None, 0))

    def test_install_hints(self):
        """With a model's code missing from mlx-vlm (streamlx's module for it
        fails to import), the error names an upgrade to the release that has
        it: a plain `pip install` leaves an older mlx-vlm as it is."""
        from streamlx.integrate import _checkpoint_loader

        qwen38, v41 = self.root / "qwen38", self.root / "v41"
        _write(qwen38, "config.json", {"model_type": "qwen4_exp"})
        _write(v41, "config.json", {"model_type": "deepseek_v41",
                                    "text_config": {"engram_layer_ids": [1]}})
        for root, module, model, version in (
                (self.root, "qwen4_exp", "Qwen4", "0.8.3"),
                (qwen38, "qwen4_exp", "Qwen3.8", "0.7.12"),
                (v41, "deepseek_v41", "DeepSeek-V4.1 with Engram layers",
                 "0.7.12")):
            with self.subTest(model=model), mock.patch.dict(
                    sys.modules, {f"streamlx.{module}": None}):
                with self.assertRaises(ImportError) as raised:
                    _checkpoint_loader(str(root))
                self.assertEqual(
                    str(raised.exception),
                    f"{model} needs mlx-vlm {version} or later: "
                    f"pip install -U 'mlx-vlm>={version}'")

    def test_tokenizer_dir(self):
        from streamlx.qwen4_exp import _tokenizer_dir

        # a tokenizer without code loads from the checkpoint
        _write(self.root, "tokenizer_config.json", {"eos_token": "<|im_end|>"})
        self.assertEqual(_tokenizer_dir(self.root, {}), self.root)
        # Qwen4's: Python code from the repository
        _write(self.root, "tokenizer_config.json", {"auto_map": {
            "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}})
        with self.assertRaisesRegex(ValueError, "tokenizer-compat"):
            _tokenizer_dir(self.root, {})
        self.assertEqual(
            _tokenizer_dir(self.root, {"trust_remote_code": True}), self.root)
        _write(self.root, "tokenizer-compat/tokenizer.json", {})
        self.assertEqual(_tokenizer_dir(self.root, {}),
                         self.root / "tokenizer-compat")
        self.assertEqual(
            _tokenizer_dir(self.root, {"trust_remote_code": True}), self.root)

    def test_eos_ids(self):
        from streamlx.qwen4_exp import _eos_ids

        cfg = json.loads((self.root / "config.json").read_text())
        self.assertIsNone(_eos_ids(self.root, cfg))
        _write(self.root, "generation_config.json",
               {"eos_token_id": [248046, 248044]})
        self.assertEqual(_eos_ids(self.root, cfg), [248046, 248044])
        # Qwen3.8's config.json names them too; the generation config wins,
        # as in mlx-lm's load_config
        self.assertEqual(_eos_ids(self.root, {"eos_token_id": 1}),
                         [248046, 248044])


QWEN4_RESPONSE = {   # tokenizer-compat/tokenizer_config.json's, its parts
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {
        "reasoning_content": {"open": "<think>", "close": "</think>",
                              "content": "text"},
        "tool_calls": {"open_pattern": "<tool_call>\\r?\\n<function=(?P<name>.*?)>",
                       "close": "</tool_call>", "repeats": True,
                       "content": "xml-inline"},
        "content": {"close_pattern": "<\\|im_end\\|>\\s*", "content": "text"}}}
INKLING2_RESPONSE = {
    "start_anchor_pattern": "",
    "fields": {
        "reasoning_content": {
            "open_pattern": "(?:<\\|message_model\\|>[^<]*)?<\\|content_thinking\\|>",
            "close": "<|end_message|>", "content": "text"},
        "content": {
            "open_pattern": "(?:<\\|message_model\\|>[^<]*)?<\\|content_text\\|>",
            "close": "<|end_message|>", "content": "text"},
        "tool_calls": {
            "open_pattern": "(?:<\\|message_model\\|>[^<]*)?<\\|content_invoke_tool_json\\|>",
            "close": "<|end_message|>", "content": "json"}}}


class ReplyFraming(unittest.TestCase):
    def _tokenizer(self, template, added):
        import types

        return types.SimpleNamespace(
            init_kwargs={"response_template": template},
            response_transitions=None,
            get_added_vocab=lambda: {t: i for i, t in enumerate(added)})

    def test_qwen4_left_to_mlx_lm(self):
        """Qwen4's answer is plain text after the header and its tool calls
        open with a text pattern: framing would drop both, so it doesn't
        frame, and mlx-lm parses the reply as Qwen3.8's."""
        from streamlx.chat_formats import reply_framing

        tok = self._tokenizer(QWEN4_RESPONSE, [
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|im_start|>", "<|im_end|>"])
        self.assertFalse(reply_framing(tok))
        self.assertFalse(hasattr(tok, "_response_format"))
        self.assertFalse(hasattr(tok, "_tool_parser"))

    def test_inkling2_framed(self):
        from streamlx.chat_formats import reply_framing

        tok = self._tokenizer(INKLING2_RESPONSE, [
            "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>", "<|end_message|>"])
        self.assertTrue(reply_framing(tok))
        trans = tok._response_format["transitions"]
        self.assertEqual(sorted(trans), ["header", "normal", "reasoning", "tool"])
        self.assertEqual(tok._tool_call_start, "<|content_invoke_tool_json|>")
        self.assertEqual(tok._tool_parser('{"name": "ls", "arguments": {}}'),
                         {"name": "ls", "arguments": {}})


if __name__ == "__main__":
    unittest.main()
