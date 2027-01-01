"""Unit tests for the TeapotLLM inference wrapper.

No model downloads: the CT2 model and tokenizer are faked so the chat
path, reasoning-trace stripping, sampling defaults and template detection
are tested deterministically.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.teapot_llm import (  # noqa: E402
    TeapotLLM,
    _chat_sampling_defaults,
    _strip_reasoning,
)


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

    def test_detect_chat_template_qwen35(self):
        with self._tmp_config(self.QWEN_TEMPLATE) as path:
            self.assertTrue(TeapotLLM._detect_chat_template(path))

    def test_detect_chat_template_monad_style_is_not_chat(self):
        # Monad always opens a <think> block and never closes it in
        # practice; it is served through the legacy raw-completion path.
        with self._tmp_config(self.MONAD_TEMPLATE) as path:
            self.assertFalse(TeapotLLM._detect_chat_template(path))

    def test_detect_chat_template_missing_file(self):
        with self._tmp_config(missing=True) as path:
            self.assertFalse(TeapotLLM._detect_chat_template(path))

    QWEN_TEMPLATE = (
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and enable_thinking is true %}"
        "<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
    )
    MONAD_TEMPLATE = (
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


def _make_llm(chat=True, decoded="", repo="jncraton/Qwen3.5-0.8B-ct2-int8"):
    llm = TeapotLLM(model_repo=repo, model_dir="unused", device="cpu")
    llm._model = _FakeGenerator()
    llm._tokenizer = _FakeTokenizer(decoded)
    llm._kind = "generator"
    llm._initialized = True
    llm._chat = chat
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

    def test_explicit_temperature_overrides_card_default(self):
        llm = _make_llm(chat=True, decoded="ok")
        llm.generate("prompt", max_tokens=8, temperature=0.2, top_p=0.5)
        kwargs = llm._model.calls[0]
        self.assertEqual(kwargs["sampling_temperature"], 0.2)
        self.assertEqual(kwargs["sampling_topp"], 0.5)


if __name__ == "__main__":
    unittest.main()
