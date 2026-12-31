"""TeapotLLM integration for ctranslate2-based text generation.

Loads the ``jncraton/teapotllm-ct2-int8`` model from Hugging Face and
runs inference with CTranslate2 for fast, CPU-friendly LLM assistance.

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
    from sentencepiece import SentencePieceProcessor

    _TEAPOT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    ctranslate2 = None
    snapshot_download = None
    SentencePieceProcessor = None
    _TEAPOT_AVAILABLE = False

# Default model: jncraton/teapotllm-ct2-int8 (int8 quantized CTranslate2 model)
TEAPOT_MODEL_REPO = os.getenv("TEAPOT_MODEL_REPO", "jncraton/teapotllm-ct2-int8")
TEAPOT_MODEL_DIR = os.getenv(
    "TEAPOT_MODEL_DIR",
    str(Path.home() / ".cache" / "easy-searxng-mcp-server" / "teapotllm"),
)
TEAPOT_DEVICE = os.getenv("TEAPOT_DEVICE", "cpu")
TEAPOT_COMPUTE_TYPE = os.getenv("TEAPOT_COMPUTE_TYPE", "int8")


class TeapotLLM:
    """Wrapper around a CTranslate2-converted TeapotLLM model.

    Provides :meth:`generate` for text completion. The model is downloaded
    from Hugging Face on first use and cached locally.
    """

    def __init__(
        self,
        model_repo: str = TEAPOT_MODEL_REPO,
        model_dir: Optional[str] = None,
        device: str = TEAPOT_DEVICE,
        compute_type: str = TEAPOT_COMPUTE_TYPE,
    ):
        self.model_repo = model_repo
        self.model_dir = model_dir or TEAPOT_MODEL_DIR
        self.device = device
        self.compute_type = compute_type
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._initialized = False
        self._init_lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        """Download (if needed) and load the CTranslate2 model."""
        with self._init_lock:
            if self._initialized:
                return
            self._load_model()

    def _load_model(self) -> None:
        """Load the CTranslate2 model and tokenizer (call with lock held)."""
        if not _TEAPOT_AVAILABLE:
            raise ImportError(
                "ctranslate2, huggingface-hub and sentencepiece are "
                "required for TeapotLLM. "
                "Install with: pip install easy-searxng-mcp-server[llm]"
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
        self._model = ctranslate2.Generator(
            str(model_path), device=self.device, compute_type=self.compute_type
        )
        # TeapotLLM models ship a SentencePiece tokenizer.model alongside the
        # CTranslate2 weights; the model is unusable without it, so fail loudly
        # rather than emit garbage tokens.
        spm_path = model_path / "tokenizer.model"
        if not spm_path.exists():
            raise FileNotFoundError(
                f"TeapotLLM tokenizer not found at {spm_path}. "
                "The model repository must contain tokenizer.model."
            )
        self._tokenizer = SentencePieceProcessor(str(spm_path))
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
