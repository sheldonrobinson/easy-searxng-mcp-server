"""TeapotLLM integration for ctranslate2-based text generation.

Loads the inference model (default: ``jncraton/SmolLM2-135M-Instruct-ct2-int8``; override with
the consolidated ``INFERENCE_MODEL``) from Hugging Face and
runs inference with CTranslate2 for fast, CPU-friendly LLM assistance.

Tokenizer: HF ``tokenizer.json`` shipped by the published exports
(requires the ``tokenizers`` package) when present; otherwise the
ByteTokenizer export shipped as ``byte_vocab.json`` +
``tokenizer_config.json`` (``tokenizer_class: ByteTokenizer``) is used.
The upstream ``tokenization_byte.py`` remote-code module is never
imported; the byte-level mapping is re-implemented in pure Python.

Backend: decoder-only exports (e.g. MiniCPM5-1B) run through
``ctranslate2.Generator``; T5-based exports (TeapotLLM / TinyTeapot are
fine-tuned Flan-T5 models) run through ``ctranslate2.Translator``. The
backend is auto-detected at load time.

Chat models: exports shipping an ``<|im_start|>``-style ``chat_template``
in ``tokenizer_config.json`` are served through the matching chat format.
Two flavors are detected:

- **Qwen3.5 (``enable_thinking`` conditional present)** - e.g. the Qwen3.5
  profiles. Prompts are sent as a single user turn with the non-thinking
  prefill (``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``) so
  reasoning traces never appear in the output; any ``<think>...</think>``
  content that does leak through is stripped defensively before returning.
  Reasoning-capable callers can pass ``thinking=True`` to
  :meth:`TeapotLLM.generate` to get the thinking prefill instead; the
  reasoning trace is still stripped and only the final answer is returned
  (an unterminated trace yields an empty string).
  Sampling follows the Qwen3.5 cards (``sampling_topk=20``; non-thinking
  text defaults of ``temperature=1.0, top_p=1.00`` for the 0.8B export and
  ``temperature=0.7, top_p=0.80`` for the 4B export). ctranslate2 has no
  ``presence_penalty`` or ``min_p`` knobs, so the cards' ``presence_penalty``
  and ``min_p=0.0`` values cannot be applied (both are display-only hints;
  ``min_p=0.0`` is ctranslate2's implicit default).
- **Generic ``<|im_start|>`` (no ``enable_thinking`` conditional)** - e.g.
  SmolLM2-Instruct exports. The prompt is wrapped as a single user turn
  with the standard ``<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n``
  scaffold (no thinking block). For SmolLM2 exports the upstream default
  system message (``You are a helpful AI assistant named SmolLM, trained by
  Hugging Face``) is prepended in a system turn, matching the upstream
  template. Sampling follows the upstream card for the known export
  (SmolLM2: ``temperature=0.2, top_p=0.9``); other exports fall back to
  ``temperature=0.7, top_p=0.9``.

Exports without an ``<|im_start|>assistant`` marker in the template (e.g.
void.1, whose ``tokenizer_config.json`` ships no ``chat_template`` at all)
are served through the legacy raw-completion path with the same return
contract.

Device: ``INFERENCE_DEVICE=auto`` (the default) picks CUDA when
CTranslate2 reports a GPU and CPU otherwise. On machines where a GPU is
visible but the CUDA 12 runtime libraries (e.g. ``cublas64_12.dll``) are
missing, the first decode fails with a ``RuntimeError``; ``auto`` then
falls back to CPU with a warning on stderr. An explicit ``cuda`` /
``cpu`` setting is honored exactly and fails loudly instead of
silently changing backends.

This is an optional capability: if ``ctranslate2``, ``huggingface-hub`` or ``tokenizers``
are not installed, all methods gracefully degrade and the provider
raises ``SearchError`` explaining how to enable LLM features.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

try:
    import ctranslate2
    from huggingface_hub import snapshot_download

    _CT2_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    ctranslate2 = None
    snapshot_download = None
    _CT2_AVAILABLE = False

_TEAPOT_AVAILABLE = _CT2_AVAILABLE


def _env(primary: str, default: str = "") -> str:
    """Resolve ``primary`` env var, falling back to ``default``.

    Empty strings are treated as unset.
    """
    return (os.getenv(primary) or "").strip() or default


# Import-time defaults. Kept for backwards compatibility; the effective
# configuration is resolved at call time in ``TeapotLLM.__init__`` so values
# exported by the profile/CLI layer (INFERENCE_MODEL_* / INFERENCE_MODEL)
# take effect even when they are set after this module was imported.
# Default model: jncraton/SmolLM2-135M-Instruct-ct2-int8 (int8 quantized CTranslate2 model; the lite profile default)
DEFAULT_INFERENCE_MODEL_REPO = "jncraton/SmolLM2-135M-Instruct-ct2-int8"
INFERENCE_MODEL_DIR = _env(
    "INFERENCE_MODEL_DIR",
    str(Path.home() / ".cache" / "easy-searxng-mcp-server" / "inference-model"),
)
INFERENCE_DEVICE = _env("INFERENCE_DEVICE", "auto")
INFERENCE_COMPUTE_TYPE = _env("INFERENCE_COMPUTE_TYPE", "auto")

# Markers that indicate the CUDA 12 runtime libraries are missing or
# unloadable (as opposed to a genuine model/config error). Only used to
# trigger the ``device='auto'`` CPU fallback; explicit device choices
# never fall back.
_CUDA_RUNTIME_MARKERS = ("cublas", "cudnn", ".dll", "cuda")


def _cuda_runtime_missing(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _CUDA_RUNTIME_MARKERS)


def _strip_reasoning(text: str, thinking: bool = False) -> str:
    """Remove ``<think>...</think>`` reasoning traces from model output.

    Qwen3.5 reasoning models emit thinking content signified by
    ``<think>\\n...</think>\\n\\n`` before the final answer. With the
    non-thinking prefill there should be nothing to strip; this is a
    defensive pass so reasoning never leaks into downstream consumers.

    ``thinking=True`` means the prompt ended with the ``<think>`` prefill,
    so everything the model decoded *is* the reasoning trace until it
    emits ``</think>``. An unterminated trace (ran out of tokens while
    reasoning) therefore yields an empty string: there is no final answer
    to return. In non-thinking mode an opened-but-unterminated block is
    dropped for the same reason.
    """
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip("\n")
    if thinking or "<think>" in text:
        # No closing tag: the whole decode is an unterminated reasoning
        # trace. Returning it would pollute the caller with raw reasoning.
        return ""
    return text.lstrip("\n")


def _chat_sampling_defaults(repo: str) -> dict:
    """Card-recommended non-thinking text-task sampling for Qwen3.5.

    Qwen3.5-0.8B: temperature=1.0, top_p=1.00 (top_k=20).
    Qwen3.5-4B (Instruct mode, general): temperature=0.7, top_p=0.80
    (top_k=20). Unknown sizes fall back to the 4B Instruct values.
    """
    if "0.8b" in (repo or "").lower():
        return {"temperature": 1.0, "top_p": 1.0}
    return {"temperature": 0.7, "top_p": 0.8}


def _im_start_sampling_defaults(repo: str) -> dict:
    """Card-recommended sampling for generic ``<|im_start|>`` instruct exports.

    SmolLM2 (per its model card): temperature=0.2, top_p=0.9. Unknown
    exports fall back to conservative general-purpose values
    (temperature=0.7, top_p=0.9).
    """
    if "smollm2" in (repo or "").lower():
        return {"temperature": 0.2, "top_p": 0.9}
    return {"temperature": 0.7, "top_p": 0.9}


def _im_start_system_prompt(repo: str):
    """Default system prompt for exports whose template injects one.

    The SmolLM2 ``chat_template`` prepends this system message whenever
    the conversation does not start with a system turn, which is every
    conversation this server serves (user turn only). Serving without it
    creates a train/serve mismatch; with it, the model grounds answers
    that it otherwise only paraphrases. Unknown exports get no system
    message (their templates' defaults are not knowable offline).
    """
    if "smollm2" in (repo or "").lower():
        return "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    return None


class _HfTokenizerAdapter:
    """Minimal ``tokenizer.json`` shim with the surface :class:`TeapotLLM` uses.

    The published TeapotLLM / MiniCPM CTranslate2 exports ship a HF
    ``tokenizer.json``. ``encode`` returns string pieces;
    ``decode_pieces`` maps pieces back to text.

    Supports both the tokenizers 0.x API (``Tokenizer`` is directly
    callable) and 1.x (``Tokenizer.from_file`` builds a builder that must
    be ``compile()``d into a ``CompiledTokenizer``).
    """

    def __init__(self, path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "tokenizer.json found but the 'tokenizers' package is not "
                "installed. Install the llm extra: "
                "pip install easy-searxng-mcp-server[llm]"
            ) from exc
        builder = Tokenizer.from_file(str(path))
        compile_fn = getattr(builder, "compile", None)
        self._tok = compile_fn() if callable(compile_fn) else builder
        self._vocab = self._tok.get_vocab(with_added_tokens=True)
        self._unk_id = self._vocab.get("<unk>")

    def encode(self, text, out_type=str):
        if out_type is not str:
            raise ValueError("only out_type=str is supported")
        if hasattr(self._tok, "tokenize"):  # tokenizers 1.x
            return self._tok.tokenize(text, add_special_tokens=False)
        return self._tok.encode(text, add_special_tokens=False).tokens

    def decode_pieces(self, pieces):
        ids = []
        for piece in pieces:
            token_id = self._vocab.get(piece)
            if token_id is None:
                if self._unk_id is not None:
                    ids.append(self._unk_id)
            else:
                ids.append(token_id)
        return self._tok.decode(ids, skip_special_tokens=True)


class _ByteTokenizerAdapter:
    """Pure-Python adapter for the Qwen90M-style byte tokenizer.

    IDs: 0..255 are the raw byte values (pieces ``<0xNN>``, uppercase
    hex); 256 ``<pad>``, 257 ``<bos>``, 258 ``<eos>``. Every UTF-8
    string is representable as bytes, so there is no UNK token. This
    mirrors the upstream ``tokenization_byte.py`` shipped with the
    export; the remote-code module is never imported.

    ``byte_vocab.json`` (when present) is validated against the
    deterministic 259-entry mapping; a mismatch fails loudly instead of
    emitting garbage tokens. ``<pad>`` / ``<bos>`` / ``<eos>`` are
    dropped on decode, matching the ``skip_special_tokens=True``
    behaviour of :class:`_HfTokenizerAdapter`.
    """

    _SPECIALS = {"<pad>": 256, "<bos>": 257, "<eos>": 258}

    def __init__(self, vocab_file=None):
        self._vocab = {f"<0x{i:02X}>": i for i in range(256)}
        self._vocab.update(self._SPECIALS)
        if vocab_file is not None and Path(vocab_file).exists():
            import json as _json

            try:
                with open(vocab_file, "r", encoding="utf-8") as handle:
                    loaded = _json.load(handle)
            except Exception as exc:
                raise ValueError(
                    f"TeapotLLM byte_vocab.json is not valid JSON: {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise ValueError(
                    "TeapotLLM byte_vocab.json must be a JSON object "
                    f"(token -> id), got {type(loaded).__name__}"
                )
            mismatched = [
                piece
                for piece, idx in self._vocab.items()
                if loaded.get(piece) != idx
            ]
            if mismatched:
                raise ValueError(
                    "TeapotLLM byte_vocab.json does not match the expected "
                    f"byte-level vocabulary (first mismatch: {mismatched[0]!r}); "
                    "refusing to emit garbage tokens."
                )

    def encode(self, text, out_type=str):
        if out_type is not str:
            raise ValueError("only out_type=str is supported")
        return [f"<0x{b:02X}>" for b in str(text).encode("utf-8", errors="replace")]

    def decode_pieces(self, pieces):
        out = []
        buf = bytearray()

        def flush():
            nonlocal buf
            if buf:
                out.append(bytes(buf).decode("utf-8", errors="replace"))
                buf = bytearray()

        for piece in pieces:
            if piece in self._SPECIALS:
                # Match skip_special_tokens=True of the HF adapter.
                continue
            if (
                isinstance(piece, str)
                and len(piece) == 6
                and piece.startswith("<0x")
                and piece.endswith(">")
            ):
                try:
                    value = int(piece[3:5], 16)
                except ValueError:
                    value = None
                if value is not None and 0 <= value <= 255:
                    buf.append(value)
                    continue
            flush()
            out.append(str(piece))
        flush()
        return "".join(out)


class TeapotLLM:
    """Wrapper around a CTranslate2-converted TeapotLLM model.

    Provides :meth:`generate` for text completion. The model is downloaded
    from Hugging Face on first use and cached locally.
    """

    def __init__(
        self,
        model_repo: Optional[str] = None,
        model_dir: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
    ):
        # Resolved at call time (not import time) so values exported by
        # the profile/CLI layer take effect. Explicit arguments win
        # over the consolidated environment.
        self.model_repo = (
            (model_repo or "").strip()
            or _env("INFERENCE_MODEL")
            or DEFAULT_INFERENCE_MODEL_REPO
        )
        self.model_dir = (
            (model_dir or "").strip() or _env("INFERENCE_MODEL_DIR") or INFERENCE_MODEL_DIR
        )
        self.device = (device or "").strip() or _env("INFERENCE_DEVICE") or INFERENCE_DEVICE
        self.compute_type = (
            (compute_type or "").strip()
            or _env("INFERENCE_COMPUTE_TYPE")
            or INFERENCE_COMPUTE_TYPE
        )
        self._model: Optional[Any] = None
        self._kind: str = "generator"
        self._tokenizer: Optional[Any] = None
        self._initialized = False
        self._init_lock = threading.Lock()
        self._model_path: Optional[Path] = None
        # <|im_start|>-style chat support detected in tokenizer_config.json;
        # see _detect_chat_mode ("qwen35" | "im_start" | None).
        self._chat = False
        self._chat_thinking = False

    def _ensure_initialized(self) -> None:
        """Download (if needed) and load the CTranslate2 model.

        When ``device='auto'`` and the CUDA backend turns out to be
        unusable (GPU visible but CUDA 12 runtime libraries missing),
        fall back to CPU instead of failing on every generation call.
        """
        with self._init_lock:
            if self._initialized:
                return
            self._load_model()
            if self.device == "auto":
                try:
                    self._decode_once("test", max_tokens=1)
                except RuntimeError as exc:
                    if not _cuda_runtime_missing(exc):
                        raise
                    print(
                        f"[teapot_llm] CUDA backend failed ({exc}); "
                        "falling back to CPU. Set INFERENCE_DEVICE=cuda "
                        "to force CUDA or INFERENCE_DEVICE=cpu to "
                        "silence this warning.",
                        file=sys.stderr,
                    )
                    self.device = "cpu"
                    assert self._model_path is not None
                    self._model, self._kind = self._load_ct2_model(self._model_path)
                    # Re-raise if CPU is unusable too; never mask errors.
                    self._decode_once("test", max_tokens=1)

    def _decode_once(self, prompt: str, max_tokens: int = 1) -> None:
        """Run a minimal decode to verify the loaded backend works."""
        assert self._model is not None
        assert self._tokenizer is not None
        tokens = self._tokenizer.encode(prompt, out_type=str)
        if getattr(self, "_kind", "generator") == "translator":
            self._model.translate_batch(
                [tokens], beam_size=1, max_decoding_length=max_tokens
            )
        else:
            self._model.generate_batch([tokens], max_length=max_tokens)

    def _load_ct2_model(self, model_path):
        """Load the CTranslate2 model handle for ``model_path``.

        Decoder-only models (e.g. MiniCPM5-1B) load as a ``Generator``;
        T5-based exports (TeapotLLM / TinyTeapot are fine-tuned Flan-T5
        models) load as a ``Translator``. The Generator is tried first
        and falls back to the Translator on a wrong-architecture error.

        Returns ``(model, kind)`` where ``kind`` is ``"generator"`` or
        ``"translator"``.
        """
        try:
            model = ctranslate2.Generator(
                str(model_path), device=self.device, compute_type=self.compute_type
            )
            return model, "generator"
        except RuntimeError as exc:
            if "sequence generator" not in str(exc):
                raise
            model = ctranslate2.Translator(
                str(model_path), device=self.device, compute_type=self.compute_type
            )
            return model, "translator"

    def _load_model(self) -> None:
        """Load the CTranslate2 model and tokenizer (call with lock held)."""
        if not _CT2_AVAILABLE:
            raise ImportError(
                "ctranslate2 and huggingface-hub are required for "
                "TeapotLLM. Install with: pip install easy-searxng-mcp-server[llm]"
            )
        model_path = Path(self.model_dir)
        if not model_path.exists():
            model_path.mkdir(parents=True, exist_ok=True)
        if not model_path.is_dir():
            raise NotADirectoryError(f"TeapotLLM model path is not a directory: {model_path}")
        if not any(model_path.iterdir()):
            snapshot_download(
                repo_id=self.model_repo,
                local_dir=str(model_path),
            )
        self._model, self._kind = self._load_ct2_model(model_path)
        self._model_path = model_path
        # Tokenizers: HF ``tokenizer.json`` (the published TeapotLLM /
        # MiniCPM exports), or the ByteTokenizer ``byte_vocab.json`` +
        # tokenizer_config pair (e.g. void.1). The model is unusable
        # without a tokenizer, so fail loudly rather than emit garbage
        # tokens.
        hf_path = model_path / "tokenizer.json"
        byte_path = model_path / "byte_vocab.json"
        if hf_path.exists():
            self._tokenizer = _HfTokenizerAdapter(hf_path)
        elif byte_path.exists():
            # ByteTokenizer export (e.g. void.1): tokenize as raw UTF-8
            # bytes; every string is representable, so there is no UNK.
            self._tokenizer = _ByteTokenizerAdapter(byte_path)
        else:
            raise FileNotFoundError(
                f"TeapotLLM tokenizer not found: neither {hf_path} nor "
                f"{byte_path} exists. The model repository must contain "
                "tokenizer.json (tokenizers-backed) or byte_vocab.json "
                "(ByteTokenizer exports)."
            )
        self._chat_mode = self._detect_chat_mode(model_path)
        self._chat = self._chat_mode is not None
        self._chat_thinking = self._chat_mode == "qwen35"
        self._initialized = True

    @staticmethod
    def _detect_chat_mode(model_path: Path):
        """Classify the export's ``chat_template`` (or ``None`` for raw serving).

        Detection looks at ``tokenizer_config.json``:

        - ``"<|im_start|>assistant"`` + an ``enable_thinking`` conditional
          -> ``"qwen35"`` (Reasoning-capable Qwen3.5 chat serving).
        - ``"<|im_start|>assistant"`` without the conditional
          -> ``"im_start"`` (generic SmolLM2-style instruct chat serving).
        - anything else (including a missing ``chat_template``)
          -> ``None`` (legacy raw-completion path).
        """
        config_path = model_path / "tokenizer_config.json"
        try:
            import json as _json

            with open(config_path, "r", encoding="utf-8") as handle:
                config = _json.load(handle)
        except Exception:  # pylint: disable=broad-except
            return None
        if not isinstance(config, dict):
            return None
        template = config.get("chat_template")
        if not isinstance(template, str):
            return None
        if "<|im_start|>assistant" not in template:
            return None
        if "enable_thinking" in template:
            return "qwen35"
        return "im_start"

    @staticmethod
    def _detect_chat_template(model_path: Path) -> bool:
        """True when ``tokenizer_config.json`` ships a usable chat template."""
        return TeapotLLM._detect_chat_mode(model_path) is not None

    @staticmethod
    def _wrap_chat(prompt: str, thinking: bool = False) -> str:
        """Render ``prompt`` as a Qwen3.5 chat turn (user message only).

        Non-thinking mode prefills an empty think block so the model
        answers directly (the Qwen3.5 generation prompt with
        ``enable_thinking`` unset). Thinking mode prefills ``<think>``
        instead; the reasoning trace is stripped on decode.
        """
        out = (
            "<|im_start|>user\n"
            + prompt.strip()
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        return out + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")

    @staticmethod
    def _wrap_chat_im_start(prompt: str, system_prompt: Optional[str] = None) -> str:
        """Render ``prompt`` as a generic ``<|im_start|>`` instruct chat turn.

        Matches the scaffold used by SmolLM2-style instruct models: a
        single user turn followed by the assistant generation marker.
        ``system_prompt`` (when set, e.g. the SmolLM2 default) is placed
        in a system turn before the user turn, matching what the
        upstream template produces for a conversation with no system
        message. No thinking block is added - the model sees exactly
        what it is trained on.
        """
        out = ""
        if system_prompt:
            out += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        out += (
            "<|im_start|>user\n"
            + prompt.strip()
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        return out

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        thinking: bool = False,
    ) -> str:
        """Generate text completion for ``prompt``.

        When the loaded export ships a Qwen3.5-style chat template, the
        prompt is wrapped as a single user turn (non-thinking mode by
        default; pass ``thinking=True`` to enable the reasoning
        prefill). Sampling defaults follow the Qwen3.5 cards (top_k=20);
        reasoning traces are stripped from the returned text, and an
        unterminated reasoning trace yields an empty string.

        When the export ships a generic ``<|im_start|>`` instruct chat
        template (no ``enable_thinking`` conditional), the prompt is
        wrapped as a single user turn with the standard scaffold; sampling
        follows the upstream card for the known export (SmolLM2:
        ``temperature=0.2, top_p=0.9``).
        """
        self._ensure_initialized()
        assert self._model is not None
        assert self._tokenizer is not None

        if self._chat:
            if self._chat_thinking:
                if temperature is None or top_p is None:
                    defaults = _chat_sampling_defaults(self.model_repo)
                    temperature = defaults["temperature"] if temperature is None else temperature
                    top_p = defaults["top_p"] if top_p is None else top_p
                encode_text = self._wrap_chat(prompt, thinking=thinking)
            else:
                if temperature is None or top_p is None:
                    defaults = _im_start_sampling_defaults(self.model_repo)
                    temperature = defaults["temperature"] if temperature is None else temperature
                    top_p = defaults["top_p"] if top_p is None else top_p
                encode_text = self._wrap_chat_im_start(
                    prompt, system_prompt=_im_start_system_prompt(self.model_repo)
                )
        else:
            temperature = 0.7 if temperature is None else temperature
            top_p = 0.9 if top_p is None else top_p
            encode_text = prompt

        # Tokenize (CTranslate2 expects string pieces, not ids)
        tokens = self._tokenizer.encode(encode_text, out_type=str)

        extra: dict = {"sampling_topk": 20} if self._chat_thinking else {}
        if getattr(self, "_kind", "generator") == "translator":
            results = self._model.translate_batch(
                [tokens],
                beam_size=1,
                max_decoding_length=max_tokens,
                sampling_temperature=temperature,
                sampling_topp=top_p,
                **extra,
            )
            result_tokens = results[0].hypotheses[0]
        else:
            results = self._model.generate_batch(
                [tokens],
                max_length=max_tokens,
                sampling_temperature=temperature,
                sampling_topp=top_p,
                # The default (True) embeds the prompt in the returned
                # sequences; LLM-assisted features only want the
                # completion.
                include_prompt_in_result=False,
                **extra,
            )
            result_tokens = results[0].sequences[0]

        return _strip_reasoning(
            self._tokenizer.decode_pieces(result_tokens),
            thinking=thinking and self._chat_thinking,
        )


# Global singleton instance
_teapot_llm: Optional[TeapotLLM] = None


def get_teapot_llm() -> Optional[TeapotLLM]:
    """Return the global TeapotLLM singleton, or None if unavailable."""
    global _teapot_llm
    if _teapot_llm is None and _TEAPOT_AVAILABLE:
        try:
            _teapot_llm = TeapotLLM()
        except Exception as exc:
            print(f"[teapot_llm] Failed to initialize: {exc}", file=sys.stderr)
            _teapot_llm = False  # sentinel: failed, don't retry
    return None if _teapot_llm is False else _teapot_llm
