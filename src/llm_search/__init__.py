"""LLM search adapter package for Konnek SearXNG MCP Server.

Provides a Tavily-compatible interface that uses SearXNG as the backend
search engine. Implements all unified search capabilities (search, extract,
answer, videos, images, places, news) using SearXNG categories as fallback
when Tavily/Brave/Exa API keys are not configured.
"""

from .adapter import (
    SearXAdapter,
    SearXAdapterConfig,
    DEFAULT_EMBEDDINGS_DIM,
    DEFAULT_LOCAL_EMBEDDINGS_MODEL,
    DEFAULT_ASR_MODEL_REPO,
    SHERPA_DIARIZE_EMBEDDING_FILE,
    SHERPA_DIARIZE_EMBEDDING_REPO,
    SHERPA_DIARIZE_SEGMENTATION_FILE,
    SHERPA_DIARIZE_SEGMENTATION_REPO,
)

__all__ = [
    "SearXAdapter",
    "SearXAdapterConfig",
    "DEFAULT_EMBEDDINGS_DIM",
    "DEFAULT_LOCAL_EMBEDDINGS_MODEL",
    "DEFAULT_ASR_MODEL_REPO",
    "SHERPA_DIARIZE_EMBEDDING_FILE",
    "SHERPA_DIARIZE_EMBEDDING_REPO",
    "SHERPA_DIARIZE_SEGMENTATION_FILE",
    "SHERPA_DIARIZE_SEGMENTATION_REPO",
]
