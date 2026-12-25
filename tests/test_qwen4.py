"""Qwen4 (qwen4_moe) checkpoints through the Qwen3.8 loader: the loader and
draft-head dispatch, the tokenizer directory and the stop tokens. Files only:
no model is built."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _write(root: Path, name: str, obj) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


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
        from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter

        from streamlx.integrate import _checkpoint_loader
        from streamlx.pipeline_adapters import default_draft
        from streamlx.qwen4_exp import load_qwen4_exp

        self.assertIs(_checkpoint_loader(str(self.root)), load_qwen4_exp)
        self.assertIsNotNone(detect_mtp_splitter(self.root))
        self.assertEqual(default_draft(str(self.root)), (str(self.root), 3))
        self.assertEqual(default_draft(str(self.root), "none"), (None, 0))

    def test_other_vlm_loaders(self):
        from streamlx.deepseek_v41 import load_v41
        from streamlx.integrate import _checkpoint_loader
        from streamlx.qwen4_exp import load_qwen4_exp

        _write(self.root, "config.json", {"model_type": "qwen4_exp"})
        self.assertIs(_checkpoint_loader(str(self.root)), load_qwen4_exp)
        _write(self.root, "config.json", {"model_type": "deepseek_v41"})
        self.assertIsNone(_checkpoint_loader(str(self.root)))
        _write(self.root, "config.json", {
            "model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1]}})
        self.assertIs(_checkpoint_loader(str(self.root)), load_v41)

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

    @mock.patch("mlx_lm.tokenizer_utils.load")
    def test_eos_ids(self, load):
        from streamlx.qwen4_exp import _load_tokenizer

        _load_tokenizer(self.root, {})
        self.assertIsNone(load.call_args.kwargs["eos_token_ids"])
        _write(self.root, "config.json", {"eos_token_id": 1})
        _load_tokenizer(self.root, {})
        self.assertEqual(load.call_args.kwargs["eos_token_ids"], 1)
        _write(self.root, "tokenizer_config.json",
               {"auto_map": {"AutoTokenizer": []}})
        _write(self.root, "tokenizer-compat/tokenizer.json", {})
        _write(self.root, "generation_config.json",
               {"eos_token_id": [248046, 248044]})
        _load_tokenizer(self.root, {})
        load.assert_called_with(self.root / "tokenizer-compat",
                                tokenizer_config_extra={},
                                eos_token_ids=[248046, 248044])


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
