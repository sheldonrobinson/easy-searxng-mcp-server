"""Unit tests for the TeapotLLM inference wrapper.

No model downloads: the CT2 model and tokenizer are faked so the chat
path, reasoning-trace stripping, sampling defaults and template detection
are tested deterministically.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import common.teapot_llm as teapot_module  # noqa: E402
from common.teapot_llm import (  # noqa: E402
    TeapotLLM,
    _ByteTokenizerAdapter,
    _chat_sampling_defaults,
    _im_start_sampling_defaults,
    _im_start_system_prompt,
    _strip_reasoning,
)


class ModelResolutionTests(unittest.TestCase):
    """Call-time env resolution for the local inference model.

    The profile/CLI layer exports INFERENCE_MODEL_* via ``os.environ``
    after this module was imported; resolution must happen at
    construction time, not import time.
    """

    @staticmethod
    def _env(**overrides):
        base = {
            "INFERENCE_MODEL_DIR": "",
            "INFERENCE_MODEL": "",
            "INFERENCE_DEVICE": "",
            "INFERENCE_COMPUTE_TYPE": "",
        }
        base.update(overrides)
        return patch.dict(os.environ, base)

    def test_default_repo_is_smollm2_instruct(self):
        with self._env():
            llm = TeapotLLM()
        self.assertEqual(llm.model_repo, "jncraton/SmolLM2-135M-Instruct-ct2-int8")
        self.assertEqual(
            teapot_module.DEFAULT_INFERENCE_MODEL_REPO, "jncraton/SmolLM2-135M-Instruct-ct2-int8"
        )

    def test_consolidated_env_used_for_local_repo(self):
        with self._env(INFERENCE_MODEL="org/consolidated-ct2-int8"):
            llm = TeapotLLM()
        self.assertEqual(llm.model_repo, "org/consolidated-ct2-int8")

    def test_repo_env_is_ignored(self):
        # INFERENCE_MODEL_REPO was subsumed into INFERENCE_MODEL and is
        # no longer read.
        with self._env(
            INFERENCE_MODEL_REPO="org/repo-specific-ct2-int8",
        ):
            llm = TeapotLLM()
        self.assertEqual(llm.model_repo, "jncraton/SmolLM2-135M-Instruct-ct2-int8")

    def test_explicit_arg_beats_env(self):
        with self._env(
            INFERENCE_MODEL="org/consolidated-ct2-int8",
        ):
            llm = TeapotLLM(model_repo="org/explicit-ct2-int8")
        self.assertEqual(llm.model_repo, "org/explicit-ct2-int8")

    def test_env_set_after_import_is_honored(self):
        # Regression: exports applied via os.environ after
        # `import common.teapot_llm` (the profile/CLI path) take effect.
        with self._env(INFERENCE_MODEL="org/post-import-ct2-int8"):
            llm = TeapotLLM()
        self.assertEqual(llm.model_repo, "org/post-import-ct2-int8")


class StripReasoningTests(unittest.TestCase):
    def test_plain_text_passes_through(self):
        self.assertEqual(_strip_reasoning(" Paris is the capital."), " Paris is the capital.")

    def test_terminated_block_is_removed(self):
        self.assertEqual(
            _strip_reasoning("let me think...\n</think>\n\nParis."),
            "Paris.",
        )

    def test_unterminated_block_returns_empty(self):
        # Opened a reasoning block and never closed it: drop the trace.
        self.assertEqual(_strip_reasoning("<think>still thinking..."), "")

    def test_thinking_mode_unterminated_returns_empty(self):
        # The whole decode *is* the trace in thinking mode; no final answer.
        self.assertEqual(
            _strip_reasoning("reasoning without close tag", thinking=True),
            "",
        )

    def test_thinking_mode_terminated_returns_answer(self):
        self.assertEqual(
            _strip_reasoning("reasoning here\n</think>\nJupiter", thinking=True),
            "Jupiter",
        )

    def test_leaked_block_in_non_thinking_mode_is_dropped(self):
        self.assertEqual(
            _strip_reasoning("trace that never closed\n<think>more", thinking=False),
            "",
        )

    def test_leading_newlines_are_trimmed(self):
        self.assertEqual(_strip_reasoning("\n\nanswer"), "answer")


class ChatWrapAndDetectionTests(unittest.TestCase):
    def test_wrap_chat_non_thinking_prefill(self):
        out = TeapotLLM._wrap_chat("  Question?  ", thinking=False)
        self.assertEqual(
            out,
            "<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n",
        )

    def test_wrap_chat_thinking_prefill(self):
        out = TeapotLLM._wrap_chat("Question?", thinking=True)
        self.assertEqual(
            out,
            "<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )

    def test_sampling_defaults_0_8b(self):
        self.assertEqual(
            _chat_sampling_defaults("jncraton/Qwen3.5-0.8B-ct2-int8"),
            {"temperature": 1.0, "top_p": 1.0},
        )

    def test_sampling_defaults_4b(self):
        self.assertEqual(
            _chat_sampling_defaults("jncraton/Qwen3.5-4B-ct2-int8"),
            {"temperature": 0.7, "top_p": 0.8},
        )

    def test_sampling_defaults_unknown_falls_back_to_4b(self):
        self.assertEqual(
            _chat_sampling_defaults("some/other-repo"),
            {"temperature": 0.7, "top_p": 0.8},
        )

    def test_detect_chat_template_qwen35_is_qwen35_mode(self):
        with self._tmp_config(self.QWEN_TEMPLATE) as path:
            self.assertTrue(TeapotLLM._detect_chat_template(path))
            self.assertEqual(TeapotLLM._detect_chat_mode(path), "qwen35")

    def test_detect_chat_template_im_start_without_enable_thinking_is_im_start_mode(self):
        # SmolLM2-style instruct templates: im_start scaffold, no
        # enable_thinking conditional. Must be served through the generic
        # chat path.
        with self._tmp_config(self.NO_THINKING_CONDITIONAL_TEMPLATE) as path:
            self.assertTrue(TeapotLLM._detect_chat_template(path))
            self.assertEqual(TeapotLLM._detect_chat_mode(path), "im_start")

    def test_detect_chat_template_missing_file(self):
        with self._tmp_config(missing=True) as path:
            self.assertFalse(TeapotLLM._detect_chat_template(path))
            self.assertIsNone(TeapotLLM._detect_chat_mode(path))

    def test_detect_chat_template_missing_chat_template_key(self):
        # No chat_template key at all (e.g. void.1) -> raw serving.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with open(path / "tokenizer_config.json", "w", encoding="utf-8") as f:
                json.dump({"tokenizer_class": "GPT2Tokenizer"}, f)
            self.assertIsNone(TeapotLLM._detect_chat_mode(path))
            self.assertFalse(TeapotLLM._detect_chat_template(path))

    def test_detect_chat_template_not_a_config_dict(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with open(path / "tokenizer_config.json", "w", encoding="utf-8") as f:
                f.write("[]")
            self.assertIsNone(TeapotLLM._detect_chat_mode(path))

    QWEN_TEMPLATE = (
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and enable_thinking is true %}"
        "<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
    )
    NO_THINKING_CONDITIONAL_TEMPLATE = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
        "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}"
        "<|im_start|>assistant\n<think>\n{% endif %}"
    )

    def _tmp_config(self, template=None, missing=False):
        import tempfile
        import shutil

        tmp = Path(tempfile.mkdtemp())
        if not missing:
            with open(tmp / "tokenizer_config.json", "w", encoding="utf-8") as f:
                json.dump({"chat_template": template}, f)
        self.addCleanup(shutil.rmtree, tmp, True)
        return _Ctx(tmp)


class _Ctx:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self.path

    def __exit__(self, *args):
        return False


class _FakeTokenizer:
    def __init__(self, decoded):
        self.decoded = decoded
        self.encoded = []

    def encode(self, text, out_type=str):
        self.encoded.append(text)
        return ["<t>", "<t>"]

    def decode_pieces(self, pieces):
        return self.decoded


class _FakeResult:
    def __init__(self):
        self.sequences = [["<t>"]]


class _FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate_batch(self, tokens, **kwargs):
        self.calls.append(kwargs)
        return [_FakeResult()]


def _make_llm(chat=True, decoded="", repo="jncraton/Qwen3.5-0.8B-ct2-int8", mode="qwen35"):
    llm = TeapotLLM(model_repo=repo, model_dir="unused", device="cpu")
    llm._model = _FakeGenerator()
    llm._tokenizer = _FakeTokenizer(decoded)
    llm._kind = "generator"
    llm._initialized = True
    if not chat:
        mode = None
    llm._chat_mode = mode
    llm._chat = mode is not None
    llm._chat_thinking = mode == "qwen35"
    llm._ensure_initialized = lambda: None
    return llm


class GenerateWiringTests(unittest.TestCase):
    def test_chat_path_wires_prefill_and_card_sampling(self):
        llm = _make_llm(chat=True, decoded="Paris.")
        out = llm.generate("Question: capital?", max_tokens=16)
        self.assertEqual(out, "Paris.")
        encoded = llm._tokenizer.encoded[0]
        self.assertIn("<|im_start|>user\nQuestion: capital?<|im_end|>", encoded)
        self.assertTrue(encoded.endswith("<think>\n\n</think>\n\n"))
        kwargs = llm._model.calls[0]
        # Qwen3.5 cards (non-thinking, text) + CT2 Generator options.
        self.assertEqual(kwargs["sampling_topk"], 20)
        self.assertEqual(kwargs["sampling_temperature"], 1.0)
        self.assertEqual(kwargs["sampling_topp"], 1.0)
        self.assertEqual(kwargs["max_length"], 16)
        self.assertFalse(kwargs["include_prompt_in_result"])

    def test_chat_path_4b_card_sampling(self):
        llm = _make_llm(chat=True, decoded="ok", repo="jncraton/Qwen3.5-4B-ct2-int8")
        llm.generate("prompt", max_tokens=8)
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_topk"], 20)
        self.assertEqual(kwargs["sampling_temperature"], 0.7)
        self.assertEqual(kwargs["sampling_topp"], 0.8)

    def test_chat_path_thinking_prefill(self):
        llm = _make_llm(chat=True, decoded="trace\n</think>\nJupiter")
        out = llm.generate("prompt", max_tokens=8, thinking=True)
        self.assertEqual(out, "Jupiter")
        encoded = llm._tokenizer.encoded[0]
        self.assertTrue(encoded.endswith("<think>\n"))

    def test_chat_path_unterminated_reasoning_yields_empty(self):
        llm = _make_llm(chat=True, decoded="reasoning that never closes")
        out = llm.generate("prompt", max_tokens=8, thinking=True)
        self.assertEqual(out, "")

    def test_non_chat_path_uses_legacy_defaults(self):
        llm = _make_llm(chat=False, decoded="plain answer")
        out = llm.generate("raw prompt", max_tokens=8)
        self.assertEqual(out, "plain answer")
        self.assertEqual(llm._tokenizer.encoded[0], "raw prompt")
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_temperature"], 0.7)
        self.assertEqual(kwargs["sampling_topp"], 0.9)
        self.assertNotIn("sampling_topk", kwargs)
        self.assertFalse(kwargs["include_prompt_in_result"])

    def test_im_start_path_smollm2_scaffold_includes_default_system(self):
        llm = _make_llm(chat=True, decoded="ok", repo="jncraton/SmolLM2-135M-Instruct-ct2-int8", mode="im_start")
        out = llm.generate("Question?", max_tokens=8)
        self.assertEqual(out, "ok")
        encoded = llm._tokenizer.encoded[0]
        self.assertEqual(
            encoded,
            "<|im_start|>system\n"
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
            "<|im_end|>\n"
            "<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\n",
        )
        self.assertNotIn("<think>", encoded)

    def test_im_start_path_generic_export_has_no_system_scaffold(self):
        llm = _make_llm(chat=True, decoded="ok", repo="org/smollm3-instruct-ct2", mode="im_start")
        llm.generate("Question?", max_tokens=8)
        self.assertEqual(
            llm._tokenizer.encoded[0],
            "<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\n",
        )

    def test_im_start_system_prompt_repo_detection(self):
        self.assertEqual(
            _im_start_system_prompt("jncraton/SmolLM2-135M-Instruct-ct2-int8"),
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
        )
        self.assertEqual(_im_start_system_prompt("org/other-ct2"), None)
        self.assertEqual(_im_start_system_prompt(""), None)

    def test_im_start_path_smollm2_card_sampling(self):
        llm = _make_llm(chat=True, decoded="ok", repo="jncraton/SmolLM2-135M-Instruct-ct2-int8", mode="im_start")
        llm.generate("prompt", max_tokens=8)
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_temperature"], 0.2)
        self.assertEqual(kwargs["sampling_topp"], 0.9)
        self.assertNotIn("sampling_topk", kwargs)
        self.assertFalse(kwargs["include_prompt_in_result"])

    def test_im_start_path_generic_fallback_sampling(self):
        llm = _make_llm(chat=True, decoded="ok", repo="org/smollm3-instruct-ct2", mode="im_start")
        llm.generate("prompt", max_tokens=8)
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_temperature"], 0.7)
        self.assertEqual(kwargs["sampling_topp"], 0.9)
        self.assertNotIn("sampling_topk", kwargs)

    def test_im_start_thinking_flag_is_ignored(self):
        llm = _make_llm(chat=True, decoded="ok", repo="jncraton/SmolLM2-135M-Instruct-ct2-int8", mode="im_start")
        llm.generate("prompt", max_tokens=8, thinking=True)
        self.assertNotIn("<think>", llm._tokenizer.encoded[0])

    def test_im_start_chat_mode_ignores_qwen35_sampling(self):
        self.assertEqual(
            _im_start_sampling_defaults("jncraton/SmolLM2-135M-Instruct-ct2-int8"),
            {"temperature": 0.2, "top_p": 0.9},
        )
        self.assertEqual(
            _im_start_sampling_defaults("org/other-instruct-ct2"),
            {"temperature": 0.7, "top_p": 0.9},
        )

    def test_explicit_temperature_overrides_card_default(self):
        llm = _make_llm(chat=True, decoded="ok")
        llm.generate("prompt", max_tokens=8, temperature=0.2, top_p=0.5)
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_temperature"], 0.2)
        self.assertEqual(kwargs["sampling_topp"], 0.5)


class ByteTokenizerAdapterTests(unittest.TestCase):
    """Pure-Python byte tokenizer used by ByteTokenizer CT2 exports."""

    def test_encode_maps_utf8_bytes(self):
        adapter = _ByteTokenizerAdapter()
        self.assertEqual(
            adapter.encode("AB€", out_type=str),
            ["<0x41>", "<0x42>", "<0xE2>", "<0x82>", "<0xAC>"],
        )

    def test_encode_rejects_non_str_out_type(self):
        adapter = _ByteTokenizerAdapter()
        with self.assertRaises(ValueError):
            adapter.encode("A", out_type=int)

    def test_decode_roundtrip(self):
        adapter = _ByteTokenizerAdapter()
        text = "héllo wörld ✓"
        self.assertEqual(adapter.decode_pieces(adapter.encode(text)), text)

    def test_decode_drops_special_tokens_without_breaking_byte_run(self):
        adapter = _ByteTokenizerAdapter()
        self.assertEqual(
            adapter.decode_pieces(["<bos>", "<0x41>", "<eos>", "<pad>", "<0x42>"]),
            "AB",
        )

    def test_decode_non_byte_piece_appended_literally(self):
        adapter = _ByteTokenizerAdapter()
        self.assertEqual(
            adapter.decode_pieces(["<0x41>", "some-other-token", "<0x42>"]),
            "Asome-other-tokenB",
        )

    def _write_byte_vocab(self, directory, mapping):
        path = Path(directory) / "byte_vocab.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(mapping, handle)
        return path

    def test_valid_byte_vocab_is_accepted(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mapping = {f"<0x{i:02X}>": i for i in range(256)}
            mapping.update({"<pad>": 256, "<bos>": 257, "<eos>": 258})
            path = self._write_byte_vocab(tmp, mapping)
            adapter = _ByteTokenizerAdapter(path)
            self.assertEqual(adapter.encode("A"), ["<0x41>"])

    def test_tampered_byte_vocab_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mapping = {f"<0x{i:02X}>": i for i in range(256)}
            mapping.update({"<pad>": 999, "<bos>": 257, "<eos>": 258})
            path = self._write_byte_vocab(tmp, mapping)
            with self.assertRaises(ValueError):
                _ByteTokenizerAdapter(path)

    def test_non_object_byte_vocab_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_byte_vocab(tmp, ["<0x00>"])
            with self.assertRaises(ValueError):
                _ByteTokenizerAdapter(path)

    def test_invalid_json_byte_vocab_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "byte_vocab.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                _ByteTokenizerAdapter(path)


class ByteTokenizerFallbackTests(unittest.TestCase):
    """_load_model falls back to the byte tokenizer when no tokenizer.json exists."""

    def test_byte_vocab_fallback_selected_when_tokenizer_json_missing(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.bin").write_bytes(b"not-a-real-model")
            vocab = [f"<0x{i:02X}>" for i in range(256)] + ["<pad>", "<bos>", "<eos>"]
            (root / "vocabulary.json").write_text(json.dumps(vocab), encoding="utf-8")
            mapping = {piece: idx for idx, piece in enumerate(vocab)}
            (root / "byte_vocab.json").write_text(json.dumps(mapping), encoding="utf-8")
            (root / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "ByteTokenizer",
                        "bos_token": "<bos>",
                        "eos_token": "<eos>",
                        "unk_token": None,
                    }
                ),
                encoding="utf-8",
            )
            llm = TeapotLLM(model_repo="org/byte-ct2", model_dir=str(root), device="cpu")
            with patch.object(teapot_module, "ctranslate2") as fake_ct2, patch.object(
                teapot_module, "_CT2_AVAILABLE", True
            ):
                fake_ct2.Generator.return_value = _FakeGenerator()
                llm._load_model()
            self.assertIsNotNone(llm._tokenizer)
            self.assertEqual(
                llm._tokenizer.encode("Hi", out_type=str), ["<0x48>", "<0x69>"]
            )
            self.assertFalse(llm._chat)

    def test_missing_tokenizer_files_fail_loudly(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.bin").write_bytes(b"not-a-real-model")
            llm = TeapotLLM(model_repo="org/no-tok-ct2", model_dir=str(root), device="cpu")
            with patch.object(teapot_module, "ctranslate2") as fake_ct2, patch.object(
                teapot_module, "_CT2_AVAILABLE", True
            ):
                fake_ct2.Generator.return_value = _FakeGenerator()
                with self.assertRaises(FileNotFoundError):
                    llm._load_model()


if __name__ == "__main__":
    unittest.main()
