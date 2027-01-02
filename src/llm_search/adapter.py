"""
LLM search adapter for SearXNG.
Provides a Tavily-compatible interface plus unified search capabilities
(search, extract, answer, videos, images, places, news) using SearXNG
as the backend fallback when Tavily/Brave/Exa API keys are not configured.

SearXNG engine categories (see https://github.com/searxng/searxng/tree/master/searx/engines):
  general  -> web search (google, bing, duckduckgo, brave, mojeek, ...)
  news     -> news search (bing_news, google_news, ...)
  images   -> image search (bing_images, google_images, ...)
  videos   -> video search (bing_videos, google_videos, ...)
  maps     -> place/local search (openstreetmap, photon, apple_maps, ...)
"""

import asyncio
import io
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
import re
import aiohttp
import numpy as np
import yaml
from bs4 import BeautifulSoup

from common.onnx_metadata import ensure_sherpa_embedding_metadata
from common.inference import (
    inference_backend_is_openai,
    resolve_openai_base_url,
    resolve_openai_user_agent,
)

try:
    import trafilatura
except ImportError:
    trafilatura = None

try:
    from xberg import ExtractInput, extract as xberg_extract, ExtractionConfig
except ImportError:
    ExtractInput = None
    xberg_extract = None
    ExtractionConfig = None

# sherpa-onnx ASR is imported lazily (inside _SherpaOnnxASR._get_model) so
# that importing this module never pulls in the onnxruntime stack at module
# load time. The transcriber runs a sherpa-onnx int8 ONNX ASR model; the
# default follows the lite profile (csukuangfj2/sherpa-onnx-x-asr-zipformer-
# transducer-zh-en-punct-int8-2026-06-03, ~176MB). Override with the
# ASR_MODEL environment variable (a Hugging Face repo slug for the local
# backends; a model id for the cloud STT providers) or the active profile.
DEFAULT_ASR_MODEL_REPO = (
    "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03"
)

# Speaker diarization models (opt-in via SHERPA_ASR_DIARIZE=1). The
# pyannote segmentation model finds speech regions; the speaker
# embedding model computes a vector per region that FastClustering
# groups into speakers (~6MB + ~28MB). The default embedding repo
# hosts a raw torch.onnx.export of the 3D-Speaker CAMPPlus model
# (200k speakers, trained on zh+en);
# ensure_sherpa_embedding_metadata() appends the metadata records
# sherpa-onnx requires before first use.
SHERPA_DIARIZE_SEGMENTATION_REPO = (
    "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
)
SHERPA_DIARIZE_SEGMENTATION_FILE = "model.onnx"
SHERPA_DIARIZE_EMBEDDING_REPO = "welcomyou/campplus-3dspeaker-200k-onnx"
SHERPA_DIARIZE_EMBEDDING_FILE = "campplus_cn_en_common_200k.onnx"
_SHERPA_DIARIZE_TRUTHY = {"1", "true", "yes", "on"}


def _env_or_default(env_name, default):
    """Read a model-config env var, falling back to ``default``.

    Command-line options (or profile presets) are mapped onto these
    environment variables by ``main._apply_model_options``, so the
    adapter only ever reads one source here.
    """
    value = (os.getenv(env_name) or "").strip()
    return value or default


def _asr_model():
    """Speech transcription model for the local backends (env ``ASR_MODEL``).

    Interpreted as a Hugging Face repo slug. The cloud STT providers
    interpret the same variable as a model id (see ``common.cloud_stt``).
    """
    return _env_or_default("ASR_MODEL", DEFAULT_ASR_MODEL_REPO)


# ASR model kinds understood by the sherpa-onnx backends.
ASR_MODEL_TYPES = ("transducer", "nemo_transducer", "cohere_transcribe", "whisper")


def _asr_model_type():
    """Model kind (backend) for the configured ASR model.

    Precedence: the ``SHERPA_ASR_MODEL_TYPE`` environment variable,
    then inference from the configured repo id. Repositories whose
    name contains ``cohere`` map to ``cohere_transcribe`` (the Cohere
    Transcribe 2.0 Nano export); the X-ASR repositories map to a
    plain ``transducer``; repositories containing ``whisper`` map to
    ``whisper`` (Whisper large-v3, the ultra profile); everything
    else defaults to ``nemo_transducer`` for the NeMo Parakeet TDT
    exports (including the pro profile).
    """
    explicit = (os.getenv("SHERPA_ASR_MODEL_TYPE") or "").strip().lower()
    if explicit:
        aliases = {
            "x-asr": "transducer",
            "x_asr": "transducer",
            "xasr": "transducer",
            "cohere": "cohere_transcribe",
            "cohere_transcribe_2": "cohere_transcribe",
            "nemo": "nemo_transducer",
            "nemo-transducer": "nemo_transducer",
            "whisper-large-v3": "whisper",
        }
        explicit = aliases.get(explicit, explicit)
        if explicit not in ASR_MODEL_TYPES:
            raise ValueError(
                f"Unsupported SHERPA_ASR_MODEL_TYPE={explicit!r}. "
                f"Expected one of: {', '.join(ASR_MODEL_TYPES)}."
            )
        return explicit
    repo = (_asr_model() or "").strip().lower()
    if "cohere" in repo:
        return "cohere_transcribe"
    if "x-asr" in repo or "x_asr" in repo:
        return "transducer"
    if "whisper" in repo:
        return "whisper"
    return "nemo_transducer"


def _diar_segmentation_repo():
    """Speaker segmentation model repo.

    Configured via ``SHERPA_ASR_DIARIZE_SEGMENTATION_REPO``.
    """
    return _env_or_default(
        "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO", SHERPA_DIARIZE_SEGMENTATION_REPO
    )


def _diar_segmentation_file():
    """File within the segmentation repo.

    Configured via ``SHERPA_ASR_DIARIZE_SEGMENTATION_FILE``.
    """
    return _env_or_default(
        "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE", SHERPA_DIARIZE_SEGMENTATION_FILE
    )


def _diar_embedding_repo():
    """Speaker embedding model repo.

    Configured via ``SHERPA_ASR_DIARIZE_EMBEDDING_REPO``.
    """
    return _env_or_default(
        "SHERPA_ASR_DIARIZE_EMBEDDING_REPO", SHERPA_DIARIZE_EMBEDDING_REPO
    )


def _diar_embedding_file():
    """File within the embedding repo.

    Configured via ``SHERPA_ASR_DIARIZE_EMBEDDING_FILE``.
    """
    return _env_or_default(
        "SHERPA_ASR_DIARIZE_EMBEDDING_FILE", SHERPA_DIARIZE_EMBEDDING_FILE
    )


def _sherpa_available() -> bool:
    """Cheap sherpa-onnx availability check without importing it.

    ``importlib.util.find_spec('sherpa_onnx')`` only locates the package,
    it does not execute it, so it is safe to use for gating fallback
    paths.
    """
    import importlib.util

    try:
        return importlib.util.find_spec("sherpa_onnx") is not None
    except (ImportError, ValueError):
        return False


def _asr_available() -> bool:
    """True when some speech backend can serve transcription right now.

    Cloud providers (``ASR_PROVIDER=openai|elevenlabs|rewind|openrouter``)
    need no local packages; the local sherpa-onnx backends
    (``local|lite|pro|ultra``) are probed cheaply.
    """
    try:
        from common import cloud_stt
    except ImportError:
        return _sherpa_available()
    try:
        provider = cloud_stt.asr_provider()
    except RuntimeError:
        # Unknown ASR_PROVIDER: claim available so the configuration error
        # surfaces through the normal (loud) transcription path.
        return True
    if cloud_stt.is_local_provider(provider):
        return _sherpa_available()
    return True

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

try:
    import dailymotionx
except ImportError:
    dailymotionx = None

from pydantic import BaseModel

from shared.types import TavilyResult, TavilyResponse

# SearXNG client for unified search fallback
try:
    from searxng_mcp.adapters import HttpSearchAdapter
    from searxng_mcp.client import SearchError as SearxSearchError, SearchParameters, SearchQuery
    _SEARXNG_AVAILABLE = True
except ImportError:
    HttpSearchAdapter = None
    SearchParameters = None
    SearchQuery = None
    SearxSearchError = Exception
    _SEARXNG_AVAILABLE = False


DEFAULT_EMBEDDINGS_DIM = 384
DEFAULT_LOCAL_EMBEDDINGS_MODEL = (
    "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8"
)


class SearXAdapterConfig(BaseModel):
    """Configuration loader for SearX adapter."""

    timeout: Optional[int] = 10
    user_agent: Optional[str] = "Mozilla/5.0 (compatible; SearchBot/1.0)"
    settings: Optional[str] = None
    # VectorRAG / embeddings options
    smart: bool = False
    embeddings_url: Optional[str] = None
    embeddings_model: Optional[str] = None
    embeddings_dim: Optional[int] = DEFAULT_EMBEDDINGS_DIM
    embeddings_pooling: str = "auto"
    rerank_top_k: Optional[int] = 5


def _get_embedding_settings(cfg: SearXAdapterConfig) -> Dict[str, Any]:
    """Resolve embedding settings without enabling reranking implicitly.

    Endpoint precedence: the config value (CLI ``--embeddings-url``), then
    ``EMBEDDINGS_URL`` (including the ``openai`` alias; a full URL is
    used as-is) > the OpenAI-compatible endpoint derived from
    ``OPENAI_BASE_URL`` when no endpoint is configured and the effective
    inference backend is OpenAI. The remote bearer token is resolved in
    ``_VectorRAG`` (an explicitly configured custom endpoint requires
    ``JINA_API_KEY``; the built-in default or ``openai`` alias uses
    ``JINA_API_KEY`` when set, else ``OPENAI_API_KEY``).
    """
    embeddings_url = cfg.embeddings_url or os.getenv("EMBEDDINGS_URL")
    embeddings_model = cfg.embeddings_model or os.getenv("EMBEDDINGS_MODEL")
    if (
        not embeddings_url
        and not embeddings_model
        and not inference_backend_is_openai()
    ):
        embeddings_model = DEFAULT_LOCAL_EMBEDDINGS_MODEL

    return {
        "smart": cfg.smart,
        "embeddings_url": embeddings_url,
        "embeddings_model": embeddings_model,
        "embeddings_dim": int(
            os.getenv(
                "EMBEDDINGS_DIM",
                str(
                    cfg.embeddings_dim
                    if cfg.embeddings_dim is not None
                    else DEFAULT_EMBEDDINGS_DIM
                ),
            )
        ),
        "embeddings_pooling": os.getenv(
            "EMBEDDINGS_POOLING", cfg.embeddings_pooling or "auto"
        ),
        "rerank_top_k": int(
            os.getenv("RERANK_TOP_K", str(cfg.rerank_top_k or 5))
        ),
    }


def load_searx_config(
    cfg: SearXAdapterConfig = SearXAdapterConfig(),
) -> SearXAdapterConfig:
    """Load configuration from unified YAML file."""
    default_settings = (
        Path(__file__).parent / "settings" / "tavily_defaults.yml"
    )
    defaults = yaml.safe_load(default_settings.read_text())
    if cfg.settings:
        config_path = Path(cfg.settings)
        if config_path.exists():
            settings = yaml.safe_load(config_path.read_text())
            app_settings = (
                settings["crawler"] if settings.get("crawler") else defaults["crawler"]
            )
            return SearXAdapterConfig(
                timeout=int(
                    cfg.timeout if cfg.timeout else app_settings["timeout"]
                ),
                user_agent=cfg.user_agent
                if cfg.user_agent
                else app_settings["user_agent"],
                settings=str(config_path),
                **_get_embedding_settings(cfg),
            )

    return SearXAdapterConfig(
        timeout=int(os.getenv("TAVILY_TIMEOUT", str(cfg.timeout))),
        user_agent=str(
            os.getenv("TAVILY_USER_AGENT", cfg.user_agent or "")
        ),
        settings="",
        **_get_embedding_settings(cfg),
    )




class _SherpaOnnxASR:
    """Audio/video transcription using sherpa-onnx.

    Fully offline transcription through sherpa-onnx/onnxruntime. The
    default int8 ONNX export follows the lite profile (repo
    ``csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03``,
    ~176MB, ``transducer``). The configured model repo selects the
    backend via ``_asr_model_type()``: NeMo Parakeet TDT exports
    (including the pro profile's parakeet-tdt-0.6b-ultra-int8) load as
    ``nemo_transducer``; the lite profile's X-ASR export loads as a
    plain ``transducer``; the ultra profile's Whisper large-v3 export
    loads via ``from_whisper``. Override the
    detection with ``SHERPA_ASR_MODEL_TYPE`` (``transducer`` |
    ``nemo_transducer`` | ``cohere_transcribe`` | ``whisper``).

    Video files are processed by extracting the audio track with MoviePy
    before transcription.
    """

    # Bundled model directory (relative to package)
    BUNDLED_MODEL_DIR = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "models",
        "models--csukuangfj2--sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03",
    )

    # Bundled diarization model directories (relative to package)
    BUNDLED_DIARIZE_SEGMENTATION_DIR = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "models",
        "models--csukuangfj--sherpa-onnx-pyannote-segmentation-3-0",
    )
    BUNDLED_DIARIZE_EMBEDDING_DIR = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "models",
        "models--welcomyou--campplus-3dspeaker-200k-onnx",
    )

    ACCEPTED_FILE_EXTENSIONS = [
        ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".webm",
        ".avi", ".mov", ".mkv",
    ]
    ACCEPTED_MIME_TYPE_PREFIXES = [
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/ogg",
        "audio/webm",
        "video/mp4",
        "video/x-msvideo",
        "video/quicktime",
        "video/x-matroska",
        "video/webm",
    ]

    @staticmethod
    def _bundled_dir_for_repo(repo_id):
        """Default cache dir (``models/models--<owner>--<name>``).

        Used when a custom model repo is configured via CLI/env so
        its download lands in its own directory next to the
        defaults.
        """
        safe = (repo_id or "").strip().replace("/", "--")
        return os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "models",
            f"models--{safe}",
        )

    @staticmethod
    def _resolve_diar_dir(dir_env, repo_env, repo_id, bundled_dir):
        """Resolve a diarization model cache directory.

        Precedence: explicit directory override (env/CLI), then the
        repo-derived cache directory when a custom repo is
        configured, then the bundled default directory.
        """
        configured = os.getenv(dir_env)
        if configured:
            return configured
        if os.getenv(repo_env):
            return _SherpaOnnxASR._bundled_dir_for_repo(repo_id)
        return bundled_dir

    def __init__(self):
        self._model = None
        # Resolved by ``_get_model`` from the configured repo/env.
        self._model_kind = None
        # Model selection: env/CLI-configurable repo; a local
        # directory override wins over the repo-derived cache dir.
        self._model_repo = _asr_model()
        configured_dir = os.getenv("SHERPA_ASR_MODEL_DIR")
        if configured_dir:
            self._model_dir = configured_dir
        elif (os.getenv("ASR_MODEL") or "").strip():
            self._model_dir = self._bundled_dir_for_repo(self._model_repo)
        else:
            self._model_dir = self.BUNDLED_MODEL_DIR

        # Speaker diarization (opt-in): lazy pipeline + model locations.
        self._diarizer = None
        self._diar_clusters = None
        self._diar_segmentation_dir = self._resolve_diar_dir(
            "SHERPA_ASR_DIARIZE_SEGMENTATION_DIR",
            "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO",
            _diar_segmentation_repo(),
            self.BUNDLED_DIARIZE_SEGMENTATION_DIR,
        )
        self._diar_embedding_dir = self._resolve_diar_dir(
            "SHERPA_ASR_DIARIZE_EMBEDDING_DIR",
            "SHERPA_ASR_DIARIZE_EMBEDDING_REPO",
            _diar_embedding_repo(),
            self.BUNDLED_DIARIZE_EMBEDDING_DIR,
        )

    @classmethod
    def _find_model_files(cls, model_dir, model_type=None):
        """Locate the model files under ``model_dir``.

        Returns a dict with keys ``encoder``, ``decoder`` and ``tokens``
        (plus ``joiner`` for transducer families), or ``None`` when the
        directory does not hold a complete model. Globs keep this working
        for int8 and fp32 exports (e.g. ``encoder.fp32.onnx`` or
        ``encoder-epoch-99-avg-1.int8.onnx``); onnxruntime picks up
        external weights (``encoder.int8.weights``) automatically when
        they sit next to the encoder file.

        ``model_type`` selects the file layout; it defaults to
        ``_asr_model_type()`` (env/inference). The Cohere Transcribe
        export ships ``cohere-encoder*.onnx``/``cohere-decoder*.onnx``
        and no joiner. The Whisper export ships
        ``large-v3-encoder*.onnx``/``large-v3-decoder*.onnx`` with
        ``large-v3-tokens.txt`` (int8 files preferred over fp32, which
        need their ``*.weights`` sidecars).
        """
        kind = model_type or _asr_model_type()
        directory = Path(model_dir)
        if not directory.is_dir():
            return None

        def _first(pattern):
            matches = sorted(directory.glob(pattern))
            return str(matches[0]) if matches else None

        if kind == "cohere_transcribe":
            files = {
                "encoder": _first("cohere-encoder*.onnx"),
                "decoder": _first("cohere-decoder*.onnx"),
                "tokens": _first("tokens.txt"),
            }
            return files if all(files.values()) else None

        if kind == "whisper":
            # Prefer self-contained int8 exports; fall back to the fp32
            # exports (their ``*.weights`` sidecars are loaded by
            # onnxruntime automatically when present).
            files = {
                "encoder": (
                    _first("*encoder.int8.onnx") or _first("*encoder.onnx")
                ),
                "decoder": (
                    _first("*decoder.int8.onnx") or _first("*decoder.onnx")
                ),
                "tokens": _first("*tokens.txt"),
            }
            return files if all(files.values()) else None

        files = {
            "encoder": _first("encoder*.onnx"),
            "decoder": _first("decoder*.onnx"),
            "joiner": _first("joiner*.onnx"),
            "tokens": _first("tokens.txt"),
        }
        if all(files.values()):
            return files
        return None

    def _get_model(self):
        if self._model is None:
            # Import sherpa-onnx lazily so importing this module never
            # pulls in the onnxruntime stack at module load time.
            import sherpa_onnx

            kind = _asr_model_type()
            files = self._find_model_files(self._model_dir, kind)
            if files is None:
                files = self._download_model_files(kind)
            if kind == "cohere_transcribe":
                self._model = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
                    encoder=files["encoder"],
                    decoder=files["decoder"],
                    tokens=files["tokens"],
                )
            elif kind == "whisper":
                # Multilingual large-v3: pass language="" so the
                # recognizer auto-detects the input language (the
                # default is a fixed English decoder).
                self._model = sherpa_onnx.OfflineRecognizer.from_whisper(
                    encoder=files["encoder"],
                    decoder=files["decoder"],
                    tokens=files["tokens"],
                    language="",
                    task="transcribe",
                )
            else:
                self._model = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=files["encoder"],
                    decoder=files["decoder"],
                    joiner=files["joiner"],
                    tokens=files["tokens"],
                    model_type=kind,
                )
            self._model_kind = kind
        return self._model

    def _download_model_files(self, model_type=None):
        """Download the ASR model files into the model directory.

        Covers installs where the post-install download did not run (or
        targeted a different directory). Raises an actionable error when
        the ``huggingface-hub`` package is unavailable.
        """
        kind = model_type or _asr_model_type()
        repo_id = _asr_model()
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "sherpa-onnx ASR model not found under "
                f"{self._model_dir} and huggingface-hub is not installed. "
                "Install the audio-transcription extra (all-formats), or "
                "download the model manually from "
                f"https://huggingface.co/{repo_id} into "
                f"{self._model_dir}."
            ) from exc

        # Glob patterns keep the download working for int8 and fp32
        # exports of any configured repo.
        if kind == "cohere_transcribe":
            allow_patterns = [
                "cohere-encoder*.onnx",
                "cohere-encoder*.onnx.data",
                "cohere-decoder*.onnx",
                "tokens.txt",
            ]
        elif kind == "whisper":
            # Self-contained int8 exports (plus the token table). The
            # fp32 exports pull ~6GB of *.weights sidecars; point
            # SHERPA_ASR_MODEL_DIR at a manual download for those.
            allow_patterns = [
                "*encoder.int8.onnx",
                "*decoder.int8.onnx",
                "*tokens.txt",
            ]
        else:
            allow_patterns = [
                "encoder*.onnx",
                "encoder*.onnx.data",
                "encoder*.weights",
                "decoder*.onnx",
                "joiner*.onnx",
                "tokens.txt",
                "bpe.model",
                "bpe.vocab",
            ]
        size_hints = {
            "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03": "~176MB ",
            "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8": "~672MB ",
            "csukuangfj/sherpa-onnx-whisper-large-v3": "~1.8GB ",
            "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano": "~1.8GB ",
        }
        size_hint = size_hints.get(repo_id, "")
        print(
            f"[asr] Downloading {repo_id} {size_hint}"
            f"into {self._model_dir} ...",
            flush=True,
        )
        os.makedirs(self._model_dir, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=self._model_dir,
            allow_patterns=allow_patterns,
        )
        files = self._find_model_files(self._model_dir, kind)
        if files is None:
            raise RuntimeError(
                "ASR model download finished but the expected files are "
                f"still missing under {self._model_dir}"
            )
        return files

    # ------------------------------------------------------------------
    # Speaker diarization (opt-in via SHERPA_ASR_DIARIZE=1 or diarize=True)
    # ------------------------------------------------------------------

    @classmethod
    def _find_diar_model_files(cls, model_dir):
        """Locate the pyannote segmentation model under ``model_dir``.

        Prefers the fp32 ``model.onnx`` export over ``model.int8.onnx``
        (both are tiny; fp32 is the reference export used by the
        sherpa-onnx examples). Returns ``None`` when absent.
        """
        directory = Path(model_dir)
        if not directory.is_dir():
            return None
        exact = directory / _diar_segmentation_file()
        if exact.is_file():
            return str(exact)
        matches = sorted(directory.glob("model*.onnx"))
        return str(matches[0]) if matches else None

    @classmethod
    def _find_diar_embedding_file(cls, model_dir):
        """Locate the speaker-embedding ONNX file under ``model_dir``."""
        directory = Path(model_dir)
        if not directory.is_dir():
            return None
        exact = directory / _diar_embedding_file()
        if exact.is_file():
            return str(exact)
        matches = sorted(directory.glob("*.onnx"))
        return str(matches[0]) if matches else None

    def _download_diar_models(self):
        """Download the segmentation + embedding models (~34MB combined).

        Covers installs where the post-install download did not run.
        Raises an actionable error when ``huggingface-hub`` is
        unavailable.
        """
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Speaker diarization models not found and "
                "huggingface-hub is not installed. Install the "
                "audio-transcription extra (all-formats), or download "
                "them manually from "
                f"https://huggingface.co/{_diar_segmentation_repo()} "
                "and "
                f"https://huggingface.co/{_diar_embedding_repo()}."
            ) from exc

        jobs = (
            (
                _diar_segmentation_repo(),
                _diar_segmentation_file(),
                self._diar_segmentation_dir,
                self._find_diar_model_files,
            ),
            (
                _diar_embedding_repo(),
                _diar_embedding_file(),
                self._diar_embedding_dir,
                self._find_diar_embedding_file,
            ),
        )
        paths = []
        for repo_id, filename, target_dir, finder in jobs:
            path = finder(target_dir)
            if path is None:
                print(
                    f"[asr] Downloading diarization model {repo_id} "
                    f"({filename}) into {target_dir} ...",
                    flush=True,
                )
                os.makedirs(target_dir, exist_ok=True)
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=target_dir,
                    allow_patterns=[filename],
                )
                path = finder(target_dir)
                if path is None:
                    raise RuntimeError(
                        "Diarization model download finished but "
                        f"{filename} is still missing under "
                        f"{target_dir}"
                    )
            paths.append(path)
        # The default embedding repo hosts a raw torch.onnx.export
        # that sherpa-onnx rejects until the metadata records it
        # reads are present; ensure_sherpa_embedding_metadata()
        # appends them in place (idempotent, no-op for models that
        # already carry metadata).
        ensure_sherpa_embedding_metadata(paths[-1])
        return tuple(paths)

    def _resolve_diar_model_files(self):
        """Return ``(segmentation_model, embedding_model)`` paths."""
        seg_model = os.getenv("SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL")
        emb_model = os.getenv("SHERPA_ASR_DIARIZE_EMBEDDING_MODEL")
        found_seg = seg_model or self._find_diar_model_files(
            self._diar_segmentation_dir
        )
        found_emb = emb_model or self._find_diar_embedding_file(
            self._diar_embedding_dir
        )
        if found_seg and found_emb:
            return found_seg, found_emb
        downloaded_seg, downloaded_emb = self._download_diar_models()
        return found_seg or downloaded_seg, found_emb or downloaded_emb

    @staticmethod
    def _env_num_speakers():
        """Forced speaker count from SHERPA_ASR_NUM_SPEAKERS (or None)."""
        raw = (os.getenv("SHERPA_ASR_NUM_SPEAKERS") or "").strip()
        if not raw:
            return None
        try:
            return max(1, int(raw))
        except ValueError:
            return None

    def _diarization_requested(self, diarize=None):
        """Diarization defaults to opt-out when models exist, opt-in when they don't.

        Priority:
        1. Explicit kwarg (diarize=True/False) always wins
        2. Environment var overrides default:
           - If models exist: SHERPA_ASR_DIARIZE=0/false/no/off -> False
           - If no models: SHERPA_ASR_DIARIZE=1/true/yes/on -> True
        3. Default based on local model availability:
           - Models exist -> True (opt-out)
           - No models -> False (opt-in)
        """
        # 1. Explicit kwarg takes precedence
        if diarize is not None:
            return bool(diarize)
        
        # Check if valid diarization models exist locally
        models_exist = False
        if self._diar_segmentation_dir and self._diar_embedding_dir:
            seg_file = _SherpaOnnxASR._find_diar_model_files(
                self._diar_segmentation_dir)
            emb_file = _SherpaOnnxASR._find_diar_embedding_file(
                self._diar_embedding_dir)
            if seg_file and emb_file:
                models_exist = True
        
        # 2. Environment var can override the default
        env_val = os.getenv("SHERPA_ASR_DIARIZE", "").strip().lower()
        if env_val:
            if models_exist:
                # Models exist: env opt-out values disable diarization
                return env_val not in {"0", "false", "no", "off"}
            else:
                # No models: env opt-in values enable diarization
                return env_val in {"1", "true", "yes", "on"}
        
        # 3. Default based on model availability
        return models_exist

    def _get_diarizer(self, num_speakers=None):
        """Build (or reconfigure) the speaker diarization pipeline.

        ``num_speakers`` (kwarg or SHERPA_ASR_NUM_SPEAKERS) forces the
        cluster count; the default (``-1``) auto-detects speakers with
        a 0.5 cosine-distance threshold.
        """
        import sherpa_onnx

        forced = num_speakers if num_speakers else self._env_num_speakers()
        clusters = int(forced) if forced else -1

        if self._diarizer is not None and self._diar_clusters == clusters:
            return self._diarizer

        seg_model, emb_model = self._resolve_diar_model_files()
        # Locally provided embedding models (exact-path/dir
        # overrides or pre-bundled downloads) may still be raw
        # exports without the metadata sherpa-onnx needs; patch
        # those in place too (idempotent).
        ensure_sherpa_embedding_metadata(emb_model)
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=seg_model
                )
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=emb_model
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=clusters, threshold=0.5
            ),
        )
        if self._diarizer is None:
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        else:
            self._diarizer.set_config(config)
        self._diar_clusters = clusters
        return self._diarizer

    def _resample_for_diarization(self, path, samples, sample_rate):
        """Return 16kHz mono samples for the diarization pipeline.

        Unlike the ASR recognizer, OfflineSpeakerDiarization does not
        resample internally and expects 16kHz input. Prefer ffmpeg for
        the conversion (better quality); fall back to numpy linear
        interpolation when no ffmpeg binary is available.
        """
        if sample_rate == 16000:
            return samples, sample_rate
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".diar16k.wav")
        os.close(tmp_fd)
        try:
            if self._convert_to_wav(path, tmp_path):
                try:
                    return self._load_audio_samples(tmp_path)
                except Exception:  # pylint: disable=broad-except
                    pass
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        duration = len(samples) / float(sample_rate)
        n_new = max(1, int(round(duration * 16000)))
        x_old = np.linspace(0.0, duration, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, duration, num=n_new, endpoint=False)
        return (
            np.interp(x_new, x_old, samples).astype(np.float32),
            16000,
        )

    def _diarize_segments(self, path, samples, sample_rate):
        """Run diarization; return ``[(start_s, end_s, speaker), ...]``."""
        diar_samples, _ = self._resample_for_diarization(
            path, samples, sample_rate
        )
        diarizer = self._get_diarizer()
        result = diarizer.process(
            np.asarray(diar_samples, dtype=np.float32)
        )
        return [
            (float(seg.start), float(seg.end), int(seg.speaker))
            for seg in result.sort_by_start_time()
        ]

    @staticmethod
    def _speaker_for_time(timestamp, segments):
        """Return the index of the segment nearest to ``timestamp``.

        Timestamps inside a segment score 0; others use the distance
        to the closest boundary, so tokens in silence gaps still
        attach to the nearest speaker region.
        """
        best_index = 0
        best_distance = None
        for index, (start, end, _speaker) in enumerate(segments):
            if timestamp < start:
                distance = start - timestamp
            elif timestamp > end:
                distance = timestamp - end
            else:
                distance = 0.0
            if best_distance is None or distance < best_distance:
                best_index = index
                best_distance = distance
        return best_index

    @staticmethod
    def _join_tokens(tokens):
        """Rebuild text from ASR subword tokens.

        NeMo Parakeet TDT tokenizers mark word starts with a leading space
        (or the SentencePiece marker U+2581); continuation pieces and
        punctuation attach directly. Special tokens (``<|...|>``) carry
        timestamps but no text and are skipped.
        """
        parts = []
        for index, token in enumerate(tokens):
            token = token or ""
            if token.startswith("<|") and token.endswith("|>"):
                continue
            if not token.strip():
                continue
            if index == 0 or token[0] in (" ", "\u2581"):
                parts.append(" " + token.lstrip(" \u2581"))
            else:
                parts.append(token)
        text = "".join(parts)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _build_speaker_turns(cls, segments, tokens, timestamps):
        """Group ASR tokens into speaker turns from diarization segments.

        Consecutive segments of the same speaker merge into one turn
        spanning their combined time range. Returns
        ``[(start, end, speaker, text), ...]``; empty when the
        timestamps cannot be aligned.
        """
        if not segments or len(tokens) != len(timestamps) or not timestamps:
            return []
        by_segment = [[] for _ in segments]
        previous_segment = None
        for index, timestamp in enumerate(timestamps):
            stripped = (tokens[index] or "").strip()
            if (
                previous_segment is not None
                and stripped
                and not any(ch.isalnum() for ch in stripped)
            ):
                # Punctuation-only tokens inherit the previous token's
                # segment: TDT-predicted timestamps for sentence-ending
                # punctuation can lag past the speaker change and would
                # otherwise start the next turn with a stray period.
                by_segment[previous_segment].append(index)
                continue
            previous_segment = cls._speaker_for_time(timestamp, segments)
            by_segment[previous_segment].append(index)

        turns = []
        run = []
        for position in range(len(segments)):
            if run and segments[run[-1]][2] == segments[position][2]:
                run.append(position)
                continue
            turn = cls._turn_from_run(segments, by_segment, run, tokens)
            if turn:
                turns.append(turn)
            run = [position]
        turn = cls._turn_from_run(segments, by_segment, run, tokens)
        if turn:
            turns.append(turn)
        return turns

    @staticmethod
    def _turn_from_run(segments, by_segment, run, tokens):
        """Merge one run of same-speaker segments into a turn tuple."""
        if not run:
            return None
        speaker = segments[run[0]][2]
        turn_tokens = [tokens[i] for pos in run for i in by_segment[pos]]
        text = _SherpaOnnxASR._join_tokens(turn_tokens)
        if not text:
            return None
        return (
            segments[run[0]][0],
            segments[run[-1]][1],
            speaker,
            text,
        )

    @staticmethod
    def _format_timestamp(seconds):
        """Render seconds as MM:SS (or H:MM:SS past one hour)."""
        total = max(0, int(round(seconds)))
        minutes, secs = divmod(total, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _diarized_transcript(self, path, samples, sample_rate, result, prefix):
        """Transcript with ``[MM:SS - MM:SS] SPEAKER_N:`` turns.

        Falls back to a speaker timeline appended under the plain
        transcript when token-level timestamps are unavailable.
        """
        segments = self._diarize_segments(path, samples, sample_rate)
        text = (result.text or "").strip()
        tokens = list(getattr(result, "tokens", None) or [])
        timestamps = [
            float(t) for t in (getattr(result, "timestamps", None) or [])
        ]
        if segments:
            turns = self._build_speaker_turns(segments, tokens, timestamps)
            if turns:
                body = "\n".join(
                    "[{0} - {1}] SPEAKER_{2}: {3}".format(
                        self._format_timestamp(start),
                        self._format_timestamp(end),
                        speaker,
                        turn_text,
                    )
                    for start, end, speaker, turn_text in turns
                )
                return f"### {prefix} Transcript (diarized):\n{body}"
            # No token-level alignment available: report the timeline.
            timeline = "\n".join(
                "[{0} - {1}] SPEAKER_{2}".format(
                    self._format_timestamp(start),
                    self._format_timestamp(end),
                    speaker,
                )
                for start, end, speaker in segments
            )
            return (
                f"### {prefix} Transcript:\n{text}\n\n"
                f"Speaker timeline:\n{timeline}"
            )
        return f"### {prefix} Transcript:\n{text}"

    def accepts(self, file_stream, stream_info, **kwargs):
        mimetype = (stream_info.mimetype or "").lower()
        extension = (stream_info.extension or "").lower()

        if extension in self.ACCEPTED_FILE_EXTENSIONS:
            return True

        for prefix in self.ACCEPTED_MIME_TYPE_PREFIXES:
            if mimetype.startswith(prefix):
                return True

        return False

    def _extract_audio_from_video(self, file_stream, **kwargs):
        """Extract a 16kHz mono WAV track from a video file.

        Primary path uses the ffmpeg binary bundled with imageio-ffmpeg
        (already a dependency of moviepy) with ``-ac 1`` so the ASR model
        always receives mono input; MoviePy's writer can emit stereo.
        Falls back to MoviePy extraction plus a stdlib downmix when the
        ffmpeg binary is unavailable.
        """
        import tempfile

        video_path = kwargs.get("video_path")
        tmp_video = None
        if not video_path:
            file_stream.seek(0)
            video_fd, tmp_video = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(video_fd, "wb") as f:
                f.write(file_stream.read())
            video_path = tmp_video

        audio_fd, audio_path = tempfile.mkstemp(suffix=".wav")
        os.close(audio_fd)
        try:
            if self._convert_to_wav(video_path, audio_path):
                return audio_path
            return self._extract_audio_with_moviepy(video_path, audio_path)
        finally:
            if tmp_video and os.path.exists(tmp_video):
                os.unlink(tmp_video)

    def _extract_audio_with_moviepy(self, video_path: str, audio_path: str) -> str:
        """MoviePy fallback extraction; downmixes to mono for the ASR model."""
        # moviepy 2.x removed the moviepy.editor module; 1.x used it.
        try:
            from moviepy import VideoFileClip  # moviepy >= 2.0
        except ImportError:
            try:
                from moviepy.editor import VideoFileClip  # moviepy 1.x
            except ImportError as exc:
                raise ImportError(
                    "moviepy is not installed. Install it with "
                    "pip install moviepy for video transcription support."
                ) from exc

        video = VideoFileClip(video_path)
        try:
            if video.audio is None:
                raise ValueError("Video file has no audio track")

            # moviepy 2.x removed the verbose kwarg; logger=None silences
            # progress output on both 1.x and 2.x.
            video.audio.write_audiofile(
                audio_path,
                codec="pcm_s16le",
                fps=16000,  # ASR models work well with 16kHz audio
                logger=None,
            )
        finally:
            video.close()

        return self._downmix_wav_to_mono(audio_path)

    @staticmethod
    def _downmix_wav_to_mono(audio_path: str) -> str:
        """Downmix a multi-channel PCM WAV to mono in place (stdlib only).

        The ASR pipeline consumes mono audio; a stereo WAV is averaged
        into a single channel. Mono WAVs pass through unchanged.
        """
        import array
        import wave

        with wave.open(audio_path, "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

        if nchannels <= 1 or sampwidth != 2:
            return audio_path

        samples = array.array("h", raw)
        mono = array.array(
            "h",
            (
                sum(samples[idx : idx + nchannels]) // nchannels
                for idx in range(0, len(samples), nchannels)
            ),
        )
        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(framerate)
            wf.writeframes(mono.tobytes())
        return audio_path

    @staticmethod
    def _load_audio_samples(path: str):
        """Read an audio file as mono float32 samples via soundfile.

        sherpa-onnx consumes ``(samples, sample_rate)``; stereo input is
        downmixed to mono by averaging the channels. sherpa-onnx resamples
        to the model's 16kHz internally, so the source rate is passed
        through unchanged.
        """
        try:
            import soundfile as sf
        except ImportError as exc:
            raise ImportError(
                "soundfile is not installed. Install the "
                "audio-transcription extra (all-formats) to read audio "
                "files."
            ) from exc

        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        return data.mean(axis=1), sample_rate

    @staticmethod
    def _convert_to_wav(src: str, dst: str) -> bool:
        """Convert an audio/video file to 16kHz mono WAV via ffmpeg.

        soundfile cannot read containers like m4a/aac; yt-dlp downloads
        often use them, so convert with the ffmpeg binary bundled by
        imageio-ffmpeg when available.
        """
        import subprocess

        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return False
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    src,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    dst,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=900,
            )
        except Exception:
            return False
        return os.path.exists(dst) and os.path.getsize(dst) > 0

    def _transcribe_file(
        self,
        path: str,
        prefix: str = "Audio",
        language=None,
        diarize=None,
        num_speakers=None,
    ) -> str:
        """Transcribe an audio file on disk and format the transcript.

        ``language`` selects the spoken language for the multilingual
        backends: a language code such as ``en``/``zh`` for Cohere
        Transcribe (default ``en``), or one of Whisper's language
        codes for the ultra profile's Whisper large-v3 (default
        auto-detect). Both are also configurable via
        ``SHERPA_ASR_LANGUAGE``. The transducer backends (Parakeet TDT
        / X-ASR) are language-agnostic and ignore it. Pass
        ``diarize=True`` (or set ``SHERPA_ASR_DIARIZE=1``) to label
        speaker turns; ``num_speakers`` (or
        ``SHERPA_ASR_NUM_SPEAKERS``) forces the cluster count.
        """
        samples, sample_rate = self._load_audio_samples(path)
        model = self._get_model()
        stream = model.create_stream()
        kind = getattr(self, "_model_kind", None) or _asr_model_type()
        if kind == "cohere_transcribe":
            lang = (
                language
                or os.getenv("SHERPA_ASR_LANGUAGE")
                or "en"
            ).strip() or "en"
            try:
                stream.set_option("language", lang)
            except Exception:  # pylint: disable=broad-except
                pass
        elif kind == "whisper":
            # Per-stream language override; empty means auto-detect.
            lang = (language or os.getenv("SHERPA_ASR_LANGUAGE") or "").strip()
            if lang:
                try:
                    stream.set_option("language", lang)
                except Exception:  # pylint: disable=broad-except
                    pass
        stream.accept_waveform(sample_rate, samples)
        model.decode_stream(stream)
        result = stream.result
        text = (result.text or "").strip()
        if not text:
            return "[No speech detected]"
        if not self._diarization_requested(diarize):
            return f"### {prefix} Transcript:\n{text}"
        try:
            return self._diarized_transcript(
                path, samples, sample_rate, result, prefix
            )
        except Exception as exc:  # pylint: disable=broad-except
            return (
                f"### {prefix} Transcript:\n{text}\n\n"
                f"[Speaker diarization failed: {exc}]"
            )

    def transcribe(self, file_stream, **kwargs):
        """Transcribe audio/video bytes/stream to text with sherpa-onnx.

        Video files (MP4, AVI, MOV, MKV, WebM) have their audio track
        extracted with MoviePy before transcription. Audio bytes are
        written to a temporary file first because soundfile reads file
        paths, not file-like objects. Non-WAV containers (m4a, webm
        audio, ...) are converted to 16kHz WAV via ffmpeg when available.

        Speaker diarization is opt-in: pass ``diarize=True`` or set
        ``SHERPA_ASR_DIARIZE=1``; ``num_speakers`` forces the number
        of speaker clusters (auto-detected by default).
        """
        try:
            mimetype = (kwargs.get("mimetype") or "").lower()
            extension = (kwargs.get("extension") or "").lower()
            video_path = kwargs.get("video_path")
            language = kwargs.get("language")
            diarize = kwargs.get("diarize")
            num_speakers = kwargs.get("num_speakers")

            is_video = (
                video_path is not None
                or mimetype.startswith("video/")
                or extension in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
            )

            if is_video:
                audio_path = self._extract_audio_from_video(file_stream, **kwargs)
                try:
                    return self._transcribe_file(
                        audio_path,
                        prefix="Video",
                        language=language,
                        diarize=diarize,
                        num_speakers=num_speakers,
                    )
                finally:
                    if os.path.exists(audio_path):
                        os.unlink(audio_path)

            # soundfile needs a real file path: write the stream to a temp file
            # using the declared extension.
            suffix = extension or ".wav"
            if not suffix.startswith("."):
                suffix = "." + suffix
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            try:
                file_stream.seek(0)
                with os.fdopen(tmp_fd, "wb") as f:
                    f.write(file_stream.read())
                transcribe_path = tmp_path
                if suffix not in (".wav", ".flac", ".ogg"):
                    # soundfile cannot load these containers; convert when
                    # an ffmpeg binary is available.
                    conv_path = tmp_path + ".conv.wav"
                    if self._convert_to_wav(tmp_path, conv_path):
                        transcribe_path = conv_path
                try:
                    return self._transcribe_file(
                        transcribe_path,
                        prefix="Audio",
                        language=language,
                        diarize=diarize,
                        num_speakers=num_speakers,
                    )
                finally:
                    if transcribe_path != tmp_path and os.path.exists(transcribe_path):
                        os.unlink(transcribe_path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        except Exception as exc:  # pylint: disable=broad-except
            return f"[Audio/Video transcription failed: {exc}]"


class _CloudASR:
    """Cloud speech-to-text transcription (``ASR_PROVIDER``).

    Providers: ``openai`` (default endpoint derived from
    ``OPENAI_BASE_URL``), ``elevenlabs``, ``rewind``, ``openrouter``.
    Selected with ``ASR_PROVIDER`` (default ``local`` = sherpa-onnx).
    ``ASR_MODEL`` overrides the provider's default model;
    ``STT_TRANSCRIBE_URL`` overrides the endpoint; ``STT_API_KEY``
    overrides the credential (else the provider's own key:
    ``OPENAI_API_KEY`` / ``ELEVENLABS_API_KEY`` / ``REWIND_API_KEY`` /
    ``OPENROUTER_API_KEY``).

    No diarization: speaker labels are local-backend only. Video files are
    first reduced to audio with the same extraction helpers the local path
    uses. Audio containers are uploaded as-is (no ffmpeg resampling).
    """

    def __init__(self, provider: str = ""):
        self.provider = (
            (provider or os.getenv("ASR_PROVIDER") or "").strip().lower()
        )

    @staticmethod
    def _truthy(value) -> bool:
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    def transcribe(self, file_stream, **kwargs):
        """Upload the audio/video stream to the configured cloud STT."""
        import io as _io
        import sys as _sys

        provider = self.provider or "local"
        mimetype = (kwargs.get("mimetype") or "").lower()
        extension = (kwargs.get("extension") or "").lower()
        video_path = kwargs.get("video_path")
        language = kwargs.get("language")
        diarize = kwargs.get("diarize")
        if diarize is None:
            diarize = self._truthy(os.getenv("SHERPA_ASR_DIARIZE"))
        diarize = self._truthy(diarize) if not isinstance(diarize, bool) else diarize
        if diarize:
            print(
                f"[asr] ASR_PROVIDER={provider!r} does not support speaker "
                "diarization; continuing without speaker labels. Use the "
                "local sherpa-onnx backend (SHERPA_ASR_DIARIZE=1) for "
                "diarization.",
                file=_sys.stderr,
            )

        is_video = (
            video_path is not None
            or mimetype.startswith("video/")
            or extension in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        )

        from common import cloud_stt

        if is_video:
            audio_path = _SherpaOnnxASR()._extract_audio_from_video(file_stream, **kwargs)
            prefix = "Video"
            try:
                with open(audio_path, "rb") as handle:
                    data = handle.read()
            finally:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
            filename = "audio.wav"
        else:
            if isinstance(file_stream, _io.BytesIO):
                data = file_stream.getvalue()
            else:
                file_stream.seek(0)
                data = file_stream.read()
            prefix = "Audio"
            suffix = extension or ".wav"
            if suffix and not suffix.startswith("."):
                suffix = "." + suffix
            filename = f"audio{suffix or '.wav'}"

        text = cloud_stt.transcribe_audio_bytes(
            data, filename=filename, language=language
        )
        return f"### {prefix} Transcript:\n{text}"


def _get_asr():
    """Select the configured speech backend: local sherpa-onnx backends
    (``local|lite|pro|ultra``) or cloud STT (``openai|elevenlabs|rewind|
    openrouter``)."""
    try:
        from common import cloud_stt
    except ImportError:
        return _SherpaOnnxASR()
    provider = cloud_stt.asr_provider()
    if cloud_stt.is_local_provider(provider):
        return _SherpaOnnxASR()
    return _CloudASR(provider)


class _YouTubeTranscript:
    """Retrieve YouTube video transcripts using youtube-transcript-api.

    Falls back to yt-dlp audio download + sherpa-onnx ASR when transcript
    extraction fails. No API key or headless browser required.
    """

    YOUTUBE_DOMAINS = {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "youtube-nocookie.com",
    }

    def __init__(self):
        pass

    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        """Extract YouTube video ID from a URL.

        Supports:
        - https://www.youtube.com/watch?v=VIDEO_ID
        - https://youtu.be/VIDEO_ID
        - https://www.youtube.com/embed/VIDEO_ID
        - https://www.youtube.com/v/VIDEO_ID
        """
        from urllib.parse import urlparse, parse_qs

        parsed = urlparse(url)
        hostname = parsed.hostname or ""

        if hostname in _YouTubeTranscript.YOUTUBE_DOMAINS:
            if hostname == "youtu.be":
                return parsed.path.strip("/")
            if parsed.path == "/watch":
                qs = parse_qs(parsed.query)
                return qs.get("v", [None])[0]
            if parsed.path.startswith("/embed/"):
                return parsed.path.split("/")[2]
            if parsed.path.startswith("/v/"):
                return parsed.path.split("/")[2]
        return None

    def accepts(self, url: str) -> bool:
        """Return True if the URL is a YouTube video."""
        return self.extract_video_id(url) is not None

    def get_transcript(
        self, url: str, language: Optional[str] = None
    ) -> str:
        """Fetch transcript for a YouTube video.

        Tries youtube-transcript-api first, then falls back to yt-dlp
        audio download + sherpa-onnx ASR.
        """
        video_id = self.extract_video_id(url)
        if not video_id:
            return "[Invalid YouTube URL]"

        language = language if language and language.lower() != "auto" else None

        # Try youtube-transcript-api first (no download, no API key)
        if YouTubeTranscriptApi is not None:
            try:
                transcript_list = YouTubeTranscriptApi.get_transcript(
                    video_id, languages=[language] if language else None
                )
                text = " ".join(
                    entry["text"] for entry in transcript_list if entry.get("text")
                )
                if text.strip():
                    return f"### YouTube Transcript:\n{text}"
            except Exception:
                # Fall through to yt-dlp + ASR
                pass

        # Fallback: download audio with yt-dlp and transcribe with ASR.
        # The availability probe only locates the package without
        # importing its heavy runtime.
        if yt_dlp is not None and _asr_available():
            try:
                return self._transcribe_via_yt_dlp(url, language)
            except Exception as exc:  # pylint: disable=broad-except
                return f"[YouTube transcript failed: {exc}]"

        return "[YouTube transcript unavailable]"

    def _transcribe_via_yt_dlp(
        self, url: str, language: Optional[str] = None
    ) -> str:
        """Download YouTube audio with yt-dlp and transcribe with ASR."""
        import shutil
        import tempfile

        tmpdir = tempfile.mkdtemp(prefix="yt-dlp-")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(tmpdir, "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
        }

        # yt-dlp downloads usually arrive as m4a/opus/webm, which
        # soundfile cannot load. Convert to WAV with the ffmpeg binary
        # bundled by imageio-ffmpeg when it is available.
        try:
            import imageio_ffmpeg

            ydl_opts["ffmpeg_location"] = imageio_ffmpeg.get_ffmpeg_exe()
            ydl_opts["postprocessors"] = [
                {"key": "FFmpegExtractAudio", "preferredcodec": "wav"}
            ]
        except Exception:
            pass

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                expected_path = ydl.prepare_filename(info)

            # FFmpegExtractAudio rewrites the container to .wav; otherwise
            # the original download (original extension) remains.
            base, _ = os.path.splitext(expected_path)
            audio_path = base + ".wav"
            if not os.path.exists(audio_path):
                files = sorted(str(p) for p in Path(tmpdir).iterdir() if p.is_file())
                audio_path = files[0] if files else expected_path

            extension = os.path.splitext(audio_path)[1] or ".wav"
            asr = _get_asr()
            with open(audio_path, "rb") as f:
                audio_stream = io.BytesIO(f.read())
            return asr.transcribe(
                audio_stream,
                mimetype="audio/wav" if extension == ".wav" else "",
                extension=extension,
                language=language,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class _DailymotionTranscript:
    """Retrieve Dailymotion video transcripts using the dailymotion SDK.

    Falls back to dailymotionx download + sherpa-onnx ASR.
    """

    DAILYMOTION_DOMAINS = {
        "dailymotion.com",
        "www.dailymotion.com",
        "dai.ly",
    }

    def __init__(self):
        pass

    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        """Extract Dailymotion video ID from a URL.

        Supports:
        - https://www.dailymotion.com/video/VIDEO_ID
        - https://dai.ly/VIDEO_ID
        """
        from urllib.parse import urlparse

        parsed = urlparse(url)
        hostname = parsed.hostname or ""

        if hostname in _DailymotionTranscript.DAILYMOTION_DOMAINS:
            path = parsed.path
            if path.startswith("/video/"):
                return path.strip("/").split("/", 1)[1].split("/", 1)[0]
            if hostname == "dai.ly":
                return path.strip("/")
        return None

    def accepts(self, url: str) -> bool:
        """Return True if the URL is a Dailymotion video."""
        return self.extract_video_id(url) is not None

    def get_transcript(
        self, url: str, language: Optional[str] = None
    ) -> str:
        """Fetch transcript for a Dailymotion video.

        Tries dailymotionx first, then falls back to dailymotionx
        download + sherpa-onnx ASR.
        """
        video_id = self.extract_video_id(url)
        if not video_id:
            return "[Invalid Dailymotion URL]"

        language = language if language and language.lower() != "auto" else None
        video_title = self._fetch_title(video_id)

        # Fallback: download audio/video with dailymotionx and transcribe with ASR
        if dailymotionx is not None and _asr_available():
            try:
                text = self._transcribe_via_dailymotionx(url, language)
                if video_title:
                    return f"### Dailymotion Transcript: {video_title}\n\n{text}"
                return text
            except Exception as exc:  # pylint: disable=broad-except
                return f"[Dailymotion transcript failed: {exc}]"

        return "[Dailymotion transcript unavailable]"

    def _fetch_title(self, video_id: str) -> str:
        """Fetch the Dailymotion video title via dailymotionx (best effort).

        dailymotionx does not expose a metadata API, so this resolves the
        video URL to confirm it exists. The title is not available.
        """
        if dailymotionx is None:
            return ""
        try:
            from dailymotionx.extractor import resolve_input_url

            resolve_input_url(f"https://www.dailymotion.com/video/{video_id}")
            return ""
        except Exception:
            return ""

    def _transcribe_via_dailymotionx(
        self, url: str, language: Optional[str] = None
    ) -> str:
        """Download Dailymotion video with dailymotionx and transcribe with ASR."""
        import shutil
        import tempfile
        from pathlib import Path

        if dailymotionx is None:
            raise RuntimeError("dailymotionx is not installed")

        tmpdir = tempfile.mkdtemp(prefix="dailymotionx-")
        try:
            request = dailymotionx.DownloadRequest(
                episode_url=url,
                output_dir=Path(tmpdir),
            )
            result = dailymotionx.download_episode(request)
            video_path = result.output_file

            # The download is usually a video container (mp4); label it
            # correctly so _SherpaOnnxASR.transcribe extracts the audio
            # track with MoviePy instead of feeding video bytes to the
            # ASR model.
            extension = os.path.splitext(str(video_path))[1] or ".mp4"
            mimetype = "video/mp4" if extension == ".mp4" else ""
            asr = _get_asr()
            with open(video_path, "rb") as f:
                audio_stream = io.BytesIO(f.read())
            return asr.transcribe(
                audio_stream,
                mimetype=mimetype,
                extension=extension,
                language=language,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class _VectorRAG:
    """Lightweight VectorRAG using local CTranslate2 or remote embeddings.

    Remote endpoint selection: CLI/config ``--embeddings-url`` > env
    ``EMBEDDINGS_URL`` (``openai`` resolves to
    ``{OPENAI_BASE_URL}/embeddings``; a full URL such as the Jina endpoint
    ``https://api.jina.ai/v1/embeddings`` is used as-is) > the
    OpenAI-compatible endpoint derived from ``OPENAI_BASE_URL`` when no
    endpoint is configured and the effective inference backend is OpenAI.
    The bearer token follows the endpoint: an explicitly configured
    custom endpoint requires ``JINA_API_KEY`` (``OPENAI_API_KEY`` is
    never sent to it); the built-in default (or the ``openai`` alias)
    uses ``JINA_API_KEY`` when set, else ``OPENAI_API_KEY``.
    """

    def __init__(
        self,
        embeddings_url: Optional[str] = None,
        model: str = "",
        dim: int = DEFAULT_EMBEDDINGS_DIM,
        api_key: Optional[str] = None,
        pooling: str = "auto",
    ):
        url = (embeddings_url or "").strip()
        # No endpoint configured anywhere: default to the OpenAI-compatible
        # endpoint when OpenAI serves the effective inference backend. The
        # local CTranslate2 model stays the default otherwise.
        openai_endpoint = url.lower() == "openai"
        if not url and inference_backend_is_openai():
            url = "openai"
            openai_endpoint = True
        if url.lower() == "openai":
            # Shared with the OpenAI inference provider: one base URL
            # (OPENAI_BASE_URL) and one key (OPENAI_API_KEY).
            url = f"{resolve_openai_base_url()}/embeddings"
        elif url:
            url = url.rstrip("/")
            if not url.endswith("/embeddings"):
                url = f"{url}/embeddings"

        self._embeddings_url = url or None
        self._model = model or (
            "" if self._embeddings_url else DEFAULT_LOCAL_EMBEDDINGS_MODEL
        )
        self._dim = dim
        # The bearer token follows the endpoint, mirroring the
        # transcription key matrix: an explicitly configured custom
        # endpoint (a full URL, not the 'openai' alias) requires
        # JINA_API_KEY - OPENAI_API_KEY is never sent to it; the
        # built-in default (or the 'openai' alias) uses JINA_API_KEY
        # when set (a separate token for embeddings) and
        # OPENAI_API_KEY otherwise. Do not leak api keys.
        if api_key is None:
            if url and not openai_endpoint:
                jina = os.getenv("JINA_API_KEY")
                if not jina:
                    raise RuntimeError(
                        "EMBEDDINGS_URL is set to an explicit endpoint "
                        f"({url}) but JINA_API_KEY is not set. Set "
                        "JINA_API_KEY to the bearer token for that "
                        "endpoint (the OpenAI key is never sent to a "
                        "custom endpoint), or unset EMBEDDINGS_URL to "
                        "use the default OpenAI-compatible endpoint."
                    )
                self._api_key = jina
            else:
                self._api_key = os.getenv("JINA_API_KEY") or os.getenv(
                    "OPENAI_API_KEY", ""
                )
        else:
            self._api_key = api_key
        self._pooling = (pooling or "auto").lower()
        if self._pooling not in {"auto", "mean", "cls"}:
            raise ValueError("Embedding pooling must be 'auto', 'mean', or 'cls'")

        self._encoder = None
        self._tokenizer = None
        self._db = None
        self._table = None
        self._tmpdir = None
        self._zvec = None
        self._http_session = None

    async def __aenter__(self):
        import zvec

        # zvec's create_and_open requires a path that does not exist yet;
        # it creates the directory itself. A uuid-suffixed name inside the
        # system temp dir keeps concurrent instances isolated without a
        # create-then-remove race.
        self._tmpdir = os.path.join(
            tempfile.gettempdir(), f"easy-searxng-rag_{uuid.uuid4().hex}"
        )
        try:
            dim = self._dim if self._dim > 0 else DEFAULT_EMBEDDINGS_DIM
            fields = [
                zvec.FieldSchema("id", zvec.DataType.STRING, nullable=True),
                zvec.FieldSchema("url", zvec.DataType.STRING, nullable=True),
                zvec.FieldSchema("title", zvec.DataType.STRING, nullable=True),
                zvec.FieldSchema("content", zvec.DataType.STRING, nullable=True),
                zvec.FieldSchema("text", zvec.DataType.STRING, nullable=True),
                zvec.FieldSchema("score", zvec.DataType.FLOAT, nullable=True),
            ]
            vectors = [
                zvec.VectorSchema(
                    "embedding", zvec.DataType.VECTOR_FP32, dimension=dim
                ),
            ]
            schema = zvec.CollectionSchema(
                f"results_{uuid.uuid4().hex[:8]}",
                fields=fields,
                vectors=vectors,
            )
            self._db = zvec.create_and_open(self._tmpdir, schema)
            self._table = self._db
            # Keep the module reference so add_results/rerank can build
            # zvec.Doc / zvec.Query objects after __aenter__ returns.
            self._zvec = zvec
        except Exception:
            # Clean up the temp dir if collection creation fails
            import shutil

            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
            self._db = None
            self._table = None
            self._zvec = None
            raise
        return self

    async def __aexit__(self, *exc):
        # Close the cached embeddings HTTP session first.
        if self._http_session is not None:
            session, self._http_session = self._http_session, None
            close = getattr(session, "close", None)
            if close is not None:
                try:
                    result = close()
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:  # pylint: disable=broad-except
                    pass
        # Close the zvec collection next to release file locks.
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
        if self._tmpdir:
            import shutil

            # zvec collections do not expose a portable path attribute.
            # Remove the directory this instance created instead.
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        self._db = None
        self._table = None
        self._encoder = None
        self._tokenizer = None
        self._tmpdir = None
        self._zvec = None
        self._http_session = None

    def _get_local_pooling(self) -> str:
        """Select the pooling used by the supported sentence encoders."""
        if self._pooling != "auto":
            return self._pooling
        model_name = self._model.lower().replace("\\", "/")
        if "bge-" in model_name or "granite-embedding" in model_name:
            return "cls"
        return "mean"

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        """Embed texts with a pre-converted CTranslate2 Hugging Face model."""
        try:
            import ctranslate2
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local VectorRAG embeddings require ctranslate2, "
                "huggingface-hub, and transformers. Install the "
                "'embeddings' or 'all' optional dependency group."
            ) from exc

        if self._encoder is None:
            if os.path.isdir(self._model):
                model_path = os.path.abspath(self._model)
            else:
                model_path = snapshot_download(repo_id=self._model)
            self._tokenizer = AutoTokenizer.from_pretrained(model_path)
            self._encoder = ctranslate2.Encoder(model_path, device="cpu")

        encoded = self._tokenizer(
            list(texts),
            padding=False,
            truncation=True,
            return_attention_mask=False,
        )
        input_ids = encoded["input_ids"]
        forward_kwargs = {}
        if encoded.get("token_type_ids") is not None:
            forward_kwargs["token_type_ids"] = encoded["token_type_ids"]

        output = self._encoder.forward_batch(input_ids, **forward_kwargs)
        # CTranslate2 4.5 returns a StorageView; newer versions return an
        # EncoderForwardOutput containing last_hidden_state.
        hidden_state = getattr(output, "last_hidden_state", output)
        hidden = np.array(hidden_state, dtype=np.float32)
        if hidden.ndim != 3 or hidden.shape[0] != len(texts):
            raise RuntimeError(
                "CTranslate2 returned an unexpected encoder output shape: "
                f"{hidden.shape}"
            )

        if self._get_local_pooling() == "cls":
            pooled = hidden[:, 0, :]
        else:
            lengths = np.asarray(
                [len(sequence) for sequence in input_ids], dtype=np.int64
            )
            mask = (
                np.arange(hidden.shape[1])[None, :] < lengths[:, None]
            ).astype(hidden.dtype)
            denominator = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
            pooled = (hidden * mask[..., None]).sum(axis=1) / denominator

        # Truncate the embedding axis BEFORE normalizing so norms are
        # computed exactly once. Matryoshka embeddings: the first
        # self._dim components of the last axis are themselves a valid
        # lower-dimensional embedding; prefix-truncate on the LAST axis
        # (generalized to any ndim). Do NOT use np.resize/ndarray.resize:
        # they truncate/expand the C-order flat buffer, which reshuffles
        # elements across the leading axes (e.g. batch rows) instead of
        # truncating per embedding. Truncating first is mathematically
        # identical to normalize -> truncate -> renormalize.
        actual_dim = int(pooled.shape[-1])
        if self._dim > 0 and actual_dim < self._dim:
            raise RuntimeError(
                f"Local embedding dimension mismatch: EMBEDDINGS_DIM={self._dim}, "
                f"but model {self._model!r} produced actual dimension {actual_dim}. "
                "Set EMBEDDINGS_DIM to at most the model's output dimension."
            )
        if self._dim > 0 and actual_dim > self._dim:
            target_embedding_dims = list(pooled.shape)
            target_embedding_dims[-1] = self._dim
            pooled = pooled[..., : self._dim]
        norms = np.linalg.norm(pooled, axis=-1, keepdims=True)
        vectors = pooled / np.maximum(norms, 1e-12)
        return vectors.tolist()

    async def _embed_remote(self, texts: List[str]) -> List[List[float]]:
        """Call an OpenAI-compatible embeddings endpoint.

        Endpoint resolution lives in ``_get_embedding_settings`` (CLI flag,
        then env ``EMBEDDINGS_URL`` with the ``openai`` alias, else the
        OpenAI-compatible endpoint derived from ``OPENAI_BASE_URL`` when the
        effective inference backend is OpenAI). The bearer token follows the
        endpoint: an explicitly configured custom endpoint requires
        ``JINA_API_KEY`` (``OPENAI_API_KEY`` is never sent to it); the
        built-in default (or the ``openai`` alias) uses ``JINA_API_KEY``
        when set, else ``OPENAI_API_KEY``. Jina's ``/v1/embeddings`` API is
        OpenAI-compatible, so no Jina-specific request shape is required.
        """
        headers = {
            "Content-Type": "application/json",
            "User-Agent": resolve_openai_user_agent(),
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        # The aiohttp session is created once per _VectorRAG instance and
        # reused across embed calls; it is closed in __aexit__.
        if self._http_session is None:
            self._http_session = aiohttp.ClientSession()
        session = self._http_session

        body = {
            "input": texts,
            "encoding_format": "float",
        }
        if self._model:
            body["model"] = self._model
        if self._dim > 0:
            body["dimensions"] = self._dim
        async with session.post(
            self._embeddings_url, json=body, headers=headers
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(
                    f"Embeddings endpoint returned {resp.status}: {text}"
                )
            data = await resp.json()

        items = data.get("data", [])
        if len(items) != len(texts):
            raise RuntimeError(
                f"Embeddings count mismatch: got {len(items)}, expected {len(texts)}"
            )
        return [item["embedding"] for item in items]

    async def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embed locally without a URL, or through an OpenAI-compatible URL."""
        if not texts:
            return []
        if self._embeddings_url:
            return await self._embed_remote(texts)

        # Model download, tokenization, and inference are synchronous. Keep them
        # off the MCP event loop; run_in_executor also supports Python 3.8.
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._embed_local, texts)

    async def add_results(self, results: List[Dict[str, Any]]) -> None:
        """Embed and store search results in the vector index."""
        if not results:
            return

        texts = [
            f"{r.get('title', '')} {r.get('content', '')} {r.get('url', '')}"
            for r in results
        ]
        vectors = await self._embed(texts)

        docs = []
        for i, r in enumerate(results):
            doc = self._zvec.Doc(
                id=str(uuid.uuid4()),
                vectors={"embedding": vectors[i]},
                fields={
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                    "content": r.get("content", ""),
                    "text": texts[i],
                    "score": float(r.get("score", 0)),
                },
            )
            docs.append(doc)

        self._table.insert(docs)

    async def rerank(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Embed the query and return results sorted by cosine similarity."""
        q_vec = await self._embed([query])
        query_embedding = q_vec[0]

        query_array = np.array(query_embedding, dtype=np.float32)
        docs = self._table.query(
            queries=[
                self._zvec.Query(
                    field_name="embedding", vector=query_array.tolist()
                )
            ],
            topk=top_k,
            output_fields=["id", "url", "title", "content", "text", "score"],
        )

        # Convert zvec Doc objects to plain dicts; zvec returns similarity
        # (score), so convert back to distance for the caller.
        result = []
        for doc in docs:
            result.append(
                {
                    "id": doc.id,
                    "url": doc.fields.get("url", ""),
                    "title": doc.fields.get("title", ""),
                    "content": doc.fields.get("content", ""),
                    "text": doc.fields.get("text", ""),
                    "score": doc.fields.get("score", 0.0),
                    "_distance": 1.0 - float(doc.score or 0.0),
                }
            )

        # Sort by _distance ascending (closest first)
        result.sort(key=lambda r: r.get("_distance", 0.0))
        return result


class SearXAdapter:
    """Tavily-compatible adapter that uses SearXNG as backend.

    Each instance maintains its own configuration, making it safe for
    concurrent use by multiple MCP server instances. Use
    ``configure_searx_adapter`` / ``get_searx_adapter`` for the
    shared (singleton) access pattern, or instantiate directly for
    isolated per-session adapters.
    """

    _shared_config: Optional[SearXAdapterConfig] = None

    def __init__(
        self,
        search_func: Optional[Any] = None,
        config: Optional[SearXAdapterConfig] = None,
        instance_url: Optional[str] = None,
    ):
        self._search_func = search_func
        self._config = config  # Stored for future use; crawl() takes all params explicitly
        # When bound to a specific SearXNG instance (pool member), use that
        # URL instead of the SEARXNG_URL environment variable.
        self._searxng_instance_url = instance_url

    @property
    def search_func(self) -> Optional[Any]:
        return self._search_func

    @search_func.setter
    def search_func(self, value: Any) -> None:
        self._search_func = value

    @search_func.deleter
    def search_func(self) -> None:
        del self._search_func

    @staticmethod
    async def _convert_with_xberg(
        body: bytes, media_type: str, encoding: str, url: str
    ) -> str:
        """Convert a fetched response body to Markdown using Xberg.

        YouTube and Dailymotion video URLs are transcribed via
        youtube-transcript-api (with yt-dlp + sherpa-onnx ASR fallback).
        Audio/video file inputs are transcribed with sherpa-onnx ASR
        before Xberg document extraction, so spoken content is
        captured as text.
        """
        # YouTube / Dailymotion video URL transcription (URL-based, ignores body).
        yt_transcript = _YouTubeTranscript()
        if yt_transcript.accepts(url):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, yt_transcript.get_transcript, url
            )

        dm_transcript = _DailymotionTranscript()
        if dm_transcript.accepts(url):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, dm_transcript.get_transcript, url
            )

        if xberg_extract is None:
            return ""

        # Transcribe audio/video first so Xberg receives text it can embed.
        if media_type and (
            media_type.startswith("audio/") or media_type.startswith("video/")
        ):
            try:
                asr = _get_asr()
                fake_si = type(
                    "SI",
                    (),
                    {"mimetype": media_type, "extension": ""},
                )()
                if asr.accepts(None, fake_si):
                    loop = asyncio.get_running_loop()
                    return await loop.run_in_executor(
                        None,
                        asr.transcribe,
                        io.BytesIO(body),
                        mimetype=media_type,
                        extension="",
                    )
            except Exception:
                pass

        try:

            def _run_xberg_sync() -> str:
                """Run xberg's async extract in a fresh event loop thread.

                Handles both real async extract functions and mocked (sync)
                callables used in tests.
                """
                import asyncio

                new_loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(new_loop)
                    result = xberg_extract(
                        ExtractInput(
                            kind="bytes",
                            bytes=body,
                            mime_type=media_type
                            or "application/octet-stream",
                        ),
                        ExtractionConfig(),
                    )
                    if asyncio.iscoroutine(result):
                        output = new_loop.run_until_complete(result)
                    else:
                        output = result
                finally:
                    new_loop.close()

                if not output or not output.results:
                    return ""
                document = output.results[0]
                return getattr(document, "content", "") or ""

            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, _run_xberg_sync)
        except Exception:
            return ""

    @staticmethod
    async def _fetch_raw_content(
        session: aiohttp.ClientSession,
        url: str,
        include_raw_content: bool,
        content_length: int,
        timeout: int = 10,
        user_agent: str = "Mozilla/5.0",
    ) -> Optional[Dict[str, str]]:
        """Fetch a page and extract bounded text from HTML or a document."""
        try:
            async with session.get(
                url,
                timeout=aiohttp.ClientTimeout(total=timeout),
                headers={"User-Agent": user_agent},
            ) as response:
                if response.status != 200:
                    return None

                body = await response.read()
                content_type = response.headers.get("Content-Type", "")
                media_type = content_type.split(";", 1)[0].strip().lower()
                encoding = getattr(response, "charset", None) or "utf-8"
                looks_like_html = body.lstrip().lower().startswith(
                    (b"<!doctype html", b"<html")
                )
                is_html = media_type in {
                    "text/html",
                    "application/xhtml+xml",
                } or (not media_type and looks_like_html)

                html = ""
                if is_html:
                    try:
                        html = body.decode(encoding, errors="replace")
                    except LookupError:
                        html = body.decode("utf-8", errors="replace")

                text = ""
                if is_html and trafilatura is not None:
                    try:
                        text = trafilatura.extract(
                            html, url=url, include_comments=False
                        ) or ""
                    except Exception:
                        text = ""

                if not text:
                    text = await SearXAdapter._convert_with_xberg(
                        body, media_type, encoding, url
                    )

                if is_html and not text:
                    try:
                        soup = BeautifulSoup(html, "html.parser")
                        for tag in soup(
                            ["script", "style", "nav", "header", "footer", "aside"]
                        ):
                            tag.decompose()
                        text = soup.get_text(strip=True, separator=" ")
                    except Exception:
                        text = ""

                if len(text) > content_length:
                    text = text[:content_length] + "..."

                return {
                    "url": url,
                    "text": text,
                    "raw": html if include_raw_content else "",
                }
        except Exception:
            return None

    @staticmethod
    async def crawl(
        search_results: List[Dict[str, Any]],
        query: str,
        max_results: int = 10,
        scrape_content: bool = False,
        include_raw_content: bool = False,
        content_length: int = 2500,
        timeout: int = 10,
        user_agent: str = "Mozilla/5.0",
        embeddings_url: Optional[str] = None,
        embeddings_model: Optional[str] = None,
        embeddings_dim: int = DEFAULT_EMBEDDINGS_DIM,
        rerank_top_k: int = 5,
        smart: bool = False,
        embeddings_pooling: str = "auto",
    ) -> TavilyResponse:
        """
        Convert SearXNG results to Tavily-compatible response.

        Args:
            search_results: Raw search results from SearXNG.
            query: Original search query.
            max_results: Maximum number of results to return.
            scrape_content: Whether to scrape page content.
            include_raw_content: Whether to include raw HTML.
            content_length: Maximum content length per result.
            timeout: HTTP timeout for scraping.
            user_agent: User agent string for scraping.
            embeddings_url: OpenAI-compatible endpoint. Without a URL, the
                built-in default is used: the OpenAI-compatible endpoint
                derived from OPENAI_BASE_URL when the effective inference
                backend is OpenAI, else a local pre-converted CTranslate2
                model.
            embeddings_model: Remote model name or local Hugging Face slug.
            embeddings_dim: Expected/requested embedding dimension (default: 384).
            rerank_top_k: Number of top results to return after reranking.
            smart: Enable VectorRAG reranking without requiring a remote URL.
            embeddings_pooling: Local pooling mode: auto, mean, or cls.

        Returns:
            A TavilyResponse.
        """
        start_time = time.time()
        request_id = str(uuid.uuid4())

        accepted_results = search_results[:max_results]
        raw_contents: Optional[Dict[str, tuple]] = None

        if scrape_content and accepted_results:
            urls_to_scrape = [
                r.get("url", "") for r in accepted_results if r.get("url")
            ]
            async with aiohttp.ClientSession() as scrape_session:
                tasks = [
                    SearXAdapter._fetch_raw_content(
                        scrape_session, url, include_raw_content, content_length,
                        timeout, user_agent,
                    )
                    for url in urls_to_scrape
                ]
                page_contents = await asyncio.gather(
                    *tasks, return_exceptions=True
                )
                raw_contents = {
                    content["url"]: (content["text"], content["raw"])
                    for content in page_contents
                    if content and isinstance(content, dict)
                }

        # --- VectorRAG re-ranking ------------------------------------------------
        # Keep URL-only activation for compatibility with earlier releases.
        if (smart or embeddings_url) and accepted_results:
            try:
                async with _VectorRAG(
                    embeddings_url=embeddings_url,
                    model=embeddings_model,
                    dim=embeddings_dim,
                    pooling=embeddings_pooling,
                ) as rag:
                    await rag.add_results(accepted_results)
                    reranked = await rag.rerank(query, top_k=rerank_top_k)

                    # Map reranked zvec rows back to TavilyResult
                    ordered: List[Dict[str, Any]] = []
                    for row in reranked:
                        url = row.get("url", "")
                        # Build the same result dict shape as the non-rag path
                        text_result = ""
                        raw_result = ""
                        if raw_contents and raw_contents.get(url):
                            if len(raw_contents[url]) > 0:
                                text_result = raw_contents[url][0] or ""
                            if len(raw_contents[url]) > 1:
                                raw_result = raw_contents[url][1] or ""

                        ordered.append(
                            {
                                "url": url,
                                "title": row.get("title", ""),
                                "content": row.get("content", ""),
                                "score": row.get("score", 0.0),
                                "text": text_result,
                                "raw_content": raw_result,
                                "_distance": row.get("_distance", 0.0),
                            }
                        )
                    accepted_results = ordered
                    logger = __import__("logging").getLogger(__name__)
                    logger.info(
                        "VectorRAG reranked %d results (top_k=%d)",
                        len(accepted_results),
                        rerank_top_k,
                    )
            except Exception as exc:  # pylint: disable=broad-except
                # Graceful fallback: proceed with original ranking
                logger = __import__("logging").getLogger(__name__)
                logger.warning(
                    "VectorRAG reranking failed, falling back to original ranking: %s",
                    exc,
                    exc_info=True,
                )

        # --- Build results -------------------------------------------------------
        results = []
        n_results = max(len(accepted_results), 1)
        
        for i, result in enumerate(accepted_results):
            if not result or not result.get("url"):
                continue

            # In reranked path, result is a dict with text/raw_content already set
            if "text" in result:
                text_result = result.get("text", "")
                raw_result = result.get("raw_content", "")
            else:
                url = result["url"]
                text_result = ""
                raw_result = ""
                if raw_contents and raw_contents.get(url):
                    if len(raw_contents[url]) > 0:
                        text_result = raw_contents[url][0] or ""
                    if len(raw_contents[url]) > 1:
                        raw_result = raw_contents[url][1] or ""

            # Smart score calculation with multiple signals:
            # 1. Original SearXNG score (if available)
            # 2. VectorRAG cosine similarity (if reranked)
            # 3. Keyword relevance boost
            # 4. Positional decay
            
            base_score = 0.0
            original_score = result.get("score")
            distance = result.get("_distance")
            
            if original_score and original_score > 0:
                base_score = float(original_score)
            elif distance is not None and distance >= 0:
                # Convert zvec _distance to similarity: similarity = 1 - distance
                base_score = max(0.0, min(1.0, 1.0 - float(distance)))
            
            # Keyword relevance boost: count query word matches in title/content
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            text_to_check = f"{result.get('title', '')} {result.get('content', '')}".lower()
            keyword_matches = len(query_words & set(re.findall(r'\b\w+\b', text_to_check)))
            keyword_boost = min(keyword_matches * 0.05, 0.3)  # Max 30% boost
            
            # Positional decay: exponential falloff
            # Uses 0.85^i so position 0 = 1.0, position 5 ≈ 0.44, position 10 ≈ 0.20
            position_decay = 0.85 ** i
            
            # Content length bonus: longer content slightly boosts score
            content_len = len(result.get("content", ""))
            length_bonus = min(content_len / 5000, 0.1)  # Max 10% bonus at 5000+ chars
            
            # Final score combines all signals, normalized to [0, 1]
            score = min(1.0, max(0.0, (base_score * 0.5) + keyword_boost + position_decay * 0.3 + length_bonus))

            results.append(
                TavilyResult(
                    url=result["url"],
                    title=result.get("title", ""),
                    content=result.get("content", ""),
                    score=score,
                    text=text_result,
                    raw_content=raw_result,
                )
            )

        response_time = time.time() - start_time

        return TavilyResponse(
            query=query,
            follow_up_questions=None,
            answer=None,
            images=[],
            results=results,
            response_time=response_time,
            request_id=request_id,
        )

    # ------------------------------------------------------------------
    # Unified search capabilities (SearXNG backend fallback)
    # ------------------------------------------------------------------

    async def _get_searxng_adapter(self) -> Optional[HttpSearchAdapter]:
        """Get or create an HttpSearchAdapter for SearXNG fallback searches."""
        if not _SEARXNG_AVAILABLE:
            return None
        if not hasattr(self, "_searxng_adapter") or self._searxng_adapter is None:
            instance_url = (
                self._searxng_instance_url
                or os.getenv("SEARXNG_URL", "https://searx.party")
            )
            self._searxng_adapter = HttpSearchAdapter(
                instance_url=instance_url,
                timeout=30,
                enable_bypass=False,
            )
        return self._searxng_adapter

    async def _searxng_search(
        self, query: str, categories: tuple, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Perform a SearXNG search with given categories and return unified result dicts."""
        adapter = await self._get_searxng_adapter()
        if adapter is None:
            return []

        params = SearchParameters(
            categories=categories,
            engines=("google", "bing", "duckduckgo"),
            language=kwargs.get("language", "auto"),
            max_results=kwargs.get("max_results", 5),
            time_range=kwargs.get("time_range"),
            safe_search=1,
        )
        result = await adapter.search(
            SearchQuery(text=query), parameters=params
        )

        return [
            {
                "title": item.title,
                "url": item.url,
                "content": item.content,
                "provider": "searxng",
            }
            for item in result.results
        ]

    async def unified_search(
        self, query: str, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified web search via SearXNG (categories=general)."""
        return await self._searxng_search(query, ("general",), **kwargs)

    async def unified_videos(
        self, query: str, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified video search via SearXNG (categories=videos)."""
        return await self._searxng_search(query, ("videos",), **kwargs)

    async def unified_images(
        self, query: str, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified image search via SearXNG (categories=images)."""
        return await self._searxng_search(query, ("images",), **kwargs)

    async def unified_news(
        self, query: str, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified news search via SearXNG (categories=news)."""
        return await self._searxng_search(query, ("news",), **kwargs)

    async def unified_places(
        self, query: str, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified place/local search via SearXNG (categories=maps)."""
        return await self._searxng_search(query, ("maps",), **kwargs)

    async def unified_extract(
        self, urls: List[str], **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Unified page content extraction via SearXNG backend."""
        results: List[Dict[str, Any]] = []
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30)
        ) as session:
            for url in urls:
                content = await self._fetch_raw_content(
                    session,
                    url,
                    include_raw_content=kwargs.get("include_raw_content", False),
                    content_length=kwargs.get("content_length", 2500),
                )
                if content:
                    results.append(
                        {
                            "url": content["url"],
                            "title": None,
                            "content": content["text"],
                            "provider": "searxng",
                            # Raw HTML is only populated when the caller
                            # passes include_raw_content=True (used by the
                            # SearXNG provider for link discovery).
                            "_raw_html": content.get("raw", ""),
                        }
                    )
        return results

    async def unified_answer(
        self, query: str, **kwargs: Any
    ) -> Dict[str, Any]:
        """Unified question answering via SearXNG (synthesized from search results)."""
        search_results = await self.unified_search(
            query,
            max_results=kwargs.get("max_results", 5),
            language=kwargs.get("language"),
        )
        if not search_results:
            return {
                "query": query,
                "answer": "",
                "sources": [],
                "provider": "searxng",
            }

        # Synthesize a simple answer from top results
        answer_parts: List[str] = []
        sources: List[Dict[str, Any]] = []
        for r in search_results[:3]:
            if r.get("content"):
                answer_parts.append(r["content"])
            sources.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", ""),
                    "provider": "searxng",
                }
            )

        return {
            "query": query,
            "answer": " ".join(answer_parts)[:500],
            "sources": sources,
            "provider": "searxng",
        }

    @classmethod
    def configure_searx_adapter(
        cls,
        searx_config: SearXAdapterConfig,
    ) -> None:
        cls._shared_config = searx_config

    @classmethod
    def get_searx_adapter(cls) -> "SearXAdapter":
        return cls(config=cls._shared_config)

    @classmethod
    def get_searx_config(cls) -> Optional[SearXAdapterConfig]:
        return cls._shared_config
