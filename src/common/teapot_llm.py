"""TeapotLLM integration for ctranslate2-based text generation.

Loads the inference model (default: ``jncraton/teapotllm-ct2-int8``) from Hugging Face and
runs inference with CTranslate2 for fast, CPU-friendly LLM assistance.

Tokenizer: SentencePiece ``tokenizer.model`` when present, otherwise the
HF ``tokenizer.json`` shipped by the published exports (requires the
``tokenizers`` package).

Backend: decoder-only exports (e.g. MiniCPM5-1B) run through
``ctranslate2.Generator``; T5-based exports (TeapotLLM / TinyTeapot are
fine-tuned Flan-T5 models) run through ``ctranslate2.Translator``. The
backend is auto-detected at load time.

This is an optional capability: if ``ctranslate2``, ``huggingface-hub`` or ``sentencepiece``
are not installed, all methods gracefully degrade and the provider
raises ``SearchError`` explaining how to enable LLM features.
"""

from __future__ import annotations

import os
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

try:  # pragma: no cover - optional dependency
    from sentencepiece import SentencePieceProcessor

    _SENTENCEPIECE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    SentencePieceProcessor = None
    _SENTENCEPIECE_AVAILABLE = False

_TEAPOT_AVAILABLE = _CT2_AVAILABLE


def _env(primary, legacy, default=""):
    """Resolve ``primary`` env var, falling back to ``legacy``, then ``default``.

    Empty strings are treated as unset.
    """
    value = (os.getenv(primary) or "").strip()
    if value:
        return value
    value = (os.getenv(legacy) or "").strip()
    if value:
        return value
    return default


# Default model: jncraton/teapotllm-ct2-int8 (int8 quantized CTranslate2 model)
# INFERENCE_MODEL_* are the canonical names; TEAPOT_MODEL_* are deprecated
# but still supported for backward compatibility.
INFERENCE_MODEL_REPO = _env(
    "INFERENCE_MODEL_REPO", "TEAPOT_MODEL_REPO", "jncraton/teapotllm-ct2-int8"
)
INFERENCE_MODEL_DIR = _env(
    "INFERENCE_MODEL_DIR",
    "TEAPOT_MODEL_DIR",
    str(Path.home() / ".cache" / "easy-searxng-mcp-server" / "inference-model"),
)
INFERENCE_DEVICE = _env("INFERENCE_DEVICE", "TEAPOT_DEVICE", "cpu")
INFERENCE_COMPUTE_TYPE = _env("INFERENCE_COMPUTE_TYPE", "TEAPOT_COMPUTE_TYPE", "int8")


class _HfTokenizerAdapter:
    """SentencePieceProcessor-compatible shim over a HF ``tokenizer.json``.

    The published TeapotLLM / MiniCPM CTranslate2 exports ship a HF
    ``tokenizer.json`` instead of a SentencePiece ``tokenizer.model``.
    ``encode``/``decode_pieces`` mirror the SentencePiece surface used by
    :class:`TeapotLLM` so both backends are interchangeable.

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


class TeapotLLM:
    """Wrapper around a CTranslate2-converted TeapotLLM model.

    Provides :meth:`generate` for text completion. The model is downloaded
    from Hugging Face on first use and cached locally.
    """

    def __init__(
        self,
        model_repo: str = INFERENCE_MODEL_REPO,
        model_dir: Optional[str] = None,
        device: str = INFERENCE_DEVICE,
        compute_type: str = INFERENCE_COMPUTE_TYPE,
    ):
        self.model_repo = model_repo
        self.model_dir = model_dir or INFERENCE_MODEL_DIR
        self.device = device
        self.compute_type = compute_type
        self._model: Optional[Any] = None
        self._kind: str = "generator"
        self._tokenizer: Optional[Any] = None
        self._initialized = False
        self._init_lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        """Download (if needed) and load the CTranslate2 model."""
        with self._init_lock:
            if self._initialized:
                return
            self._load_model()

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
        # Tokenizers: SentencePiece ``tokenizer.model`` (legacy exports) or
        # HF ``tokenizer.json`` (the published TeapotLLM / MiniCPM exports).
        # The model is unusable without a tokenizer, so fail loudly rather
        # than emit garbage tokens.
        spm_path = model_path / "tokenizer.model"
        hf_path = model_path / "tokenizer.json"
        if spm_path.exists():
            if not _SENTENCEPIECE_AVAILABLE:
                raise ImportError(
                    "tokenizer.model found but sentencepiece is not "
                    "installed. Install the llm extra: "
                    "pip install easy-searxng-mcp-server[llm]"
                )
            self._tokenizer = SentencePieceProcessor(str(spm_path))
        elif hf_path.exists():
            self._tokenizer = _HfTokenizerAdapter(hf_path)
        else:
            raise FileNotFoundError(
                f"TeapotLLM tokenizer not found: neither {spm_path} nor "
                f"{hf_path} exists. The model repository must contain "
                "tokenizer.model or tokenizer.json."
            )
        self._initialized = True

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate text completion for ``prompt``."""
        self._ensure_initialized()
        assert self._model is not None
        assert self._tokenizer is not None

        # Tokenize (CTranslate2 expects string pieces, not ids)
        tokens = self._tokenizer.encode(prompt, out_type=str)

        if getattr(self, "_kind", "generator") == "translator":
            results = self._model.translate_batch(
                [tokens],
                beam_size=1,
                max_decoding_length=max_tokens,
                sampling_temperature=temperature,
                sampling_topp=top_p,
            )
            result_tokens = results[0].hypotheses[0]
        else:
            results = self._model.generate_batch(
                [tokens],
                max_length=max_tokens,
                sampling_temperature=temperature,
                sampling_topp=top_p,
            )
            result_tokens = results[0].sequences[0]

        return self._tokenizer.decode_pieces(result_tokens)


# Global singleton instance
_teapot_llm: Optional[TeapotLLM] = None


def get_teapot_llm() -> Optional[TeapotLLM]:
    """Return the global TeapotLLM singleton, or None if unavailable."""
    global _teapot_llm
    if _teapot_llm is None and _TEAPOT_AVAILABLE:
        try:
            _teapot_llm = TeapotLLM()
        except Exception as exc:
            import sys
            print(f"[teapot_llm] Failed to initialize: {exc}", file=sys.stderr)
            _teapot_llm = False  # sentinel: failed, don't retry
    return None if _teapot_llm is False else _teapot_llm
