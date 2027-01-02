"""Provider router for the unified search API.

Routes requests to the appropriate provider based on explicit selection,
configured API keys, or automatic fallback to SearXNG.

SearXNG does not require an API key; it is powered by the
``SEARXNG_URL`` environment variable (default: https://searx.party).
SearXNG also supports LLM-assisted capabilities (crawl, map, research,
research_status, highlights, legal) when ctranslate2 and
huggingface-hub are installed with the inference model (default: ``jncraton/SmolLM2-135M-Instruct-ct2-int8``).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional

from .provider import BaseProvider
from .providers.brave import BraveProvider
from .providers.exa import ExaProvider
from .providers.searx import SearxProvider, _LLM_SEARCH_AVAILABLE
from .providers.tavily import TavilyProvider
from .types import (
    AnswerResponse,
    CrawlRequest,
    CrawlResponse,
    ExtractRequest,
    ExtractResponse,
    HighlightsRequest,
    HighlightsResponse,
    ImagesRequest,
    ImagesResponse,
    LegalRequest,
    LegalResponse,
    MapRequest,
    MapResponse,
    NewsRequest,
    NewsResponse,
    PlacesRequest,
    PlacesResponse,
    ResearchRequest,
    ResearchResponse,
    ResearchStatusRequest,
    ResearchStatusResponse,
    SearchProvider,
    SearchRequest,
    SearchResponse,
    SearchError,
    VideosRequest,
    VideosResponse,
)

# Provider capability matrix: which methods each provider supports
# SearXNG supports search, extract, answer, videos, images, news, places,
# plus LLM-assisted crawl, map, research, research_status, highlights, legal.
_PROVIDER_CAPABILITIES: Dict[SearchProvider, List[str]] = {
    SearchProvider.TAVILY: [
        "search", "extract", "answer", "crawl", "map",
        "research", "research_status",
    ],
    SearchProvider.BRAVE: [
        "search", "answer", "highlights", "news",
        "videos", "images", "places",
    ],
    SearchProvider.EXA: [
        "search", "extract", "answer",
        "research", "highlights", "news", "legal",
    ],
    SearchProvider.SEARXNG: [
        "search", "extract", "answer", "videos", "images", "news", "places",
        "crawl", "map", "research", "research_status", "highlights", "legal",
    ],
}

_PROVIDER_CLASSES: Dict[SearchProvider, type[BaseProvider]] = {
    SearchProvider.TAVILY: TavilyProvider,
    SearchProvider.BRAVE: BraveProvider,
    SearchProvider.EXA: ExaProvider,
    SearchProvider.SEARXNG: SearxProvider,
}


def _api_key_for(provider: SearchProvider) -> Optional[str]:
    """Return the API key env var value for a provider.

    SearXNG does not require an API key; return a placeholder when the
    LLM search adapter is available so that the router treats it as
    available.
    """
    if provider == SearchProvider.SEARXNG:
        if _LLM_SEARCH_AVAILABLE:
            return "searxng"
        return None
    env_map = {
        SearchProvider.TAVILY: "TAVILY_API_KEY",
        SearchProvider.BRAVE: "BRAVE_API_KEY",
        SearchProvider.EXA: "EXA_API_KEY",
    }
    return os.environ.get(env_map[provider])


def available_providers() -> List[SearchProvider]:
    """Return providers that are available for use.

    API-key providers are listed when their key is set. SearXNG is
    listed when the LLM search adapter is available.
    """
    available = []
    for provider in (
        SearchProvider.TAVILY,
        SearchProvider.BRAVE,
        SearchProvider.EXA,
    ):
        if _api_key_for(provider):
            available.append(provider)
    if _LLM_SEARCH_AVAILABLE:
        available.append(SearchProvider.SEARXNG)
    return available


class ProviderRouter:
    """Routes unified search requests to providers.

    Selection order:
      1. Explicit ``provider`` field on the request (if not ``auto``).
      2. First available API-key provider (Tavily → Brave → Exa) that
         supports the requested method.
      3. SearXNG fallback (when available) if it supports the method.

    Every operation also retries with SearXNG if the selected provider
    raises a ``SearchError``.
    """

    def __init__(self):
        self._instances: Dict[SearchProvider, BaseProvider] = {}
        self._lock = asyncio.Lock()
        # Optional SearXNG fallback/load-balancing pool (best-first URLs),
        # configured out-of-band via configure_searxng_pool(). Takes
        # precedence over SEARXNG_URL / SEARXNG_TOP_N environment variables.
        self._searxng_pool_urls: Optional[List[str]] = None
        self._searxng_top_n: Optional[int] = None

    def configure_searxng_pool(self, urls: List[str], top_n: int) -> None:
        """Configure the SearXNG fallback/load-balancing pool.

        ``urls`` is the ordered list of instance URLs (best first); ``top_n``
        caps the pool size. When configured, the router builds a
        :class:`SearxProvider` over this pool instead of reading
        ``SEARXNG_URL`` / ``SEARXNG_TOP_N`` from the environment. This lets
        the auto-select background thread (and the CLI) populate the pool
        without mutating global ``os.environ``.
        """
        self._searxng_pool_urls = [u.strip() for u in urls if u.strip()] or None
        self._searxng_top_n = max(1, int(top_n))
        # Invalidate any cached SearXNG provider built before the pool
        # was configured (e.g. at import/startup) so the next call
        # builds one over the new pool. Close it if a loop is running.
        old = self._instances.pop(SearchProvider.SEARXNG, None)
        if old is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                loop.create_task(self._close_provider(old))

    @staticmethod
    async def _close_provider(inst: BaseProvider) -> None:
        try:
            await inst.close()
        except Exception:
            pass

    async def _get_provider(self, provider: SearchProvider) -> BaseProvider:
        if provider in self._instances:
            return self._instances[provider]
        async with self._lock:
            if provider in self._instances:
                return self._instances[provider]
            cls = _PROVIDER_CLASSES[provider]
            if provider == SearchProvider.SEARXNG:
                if self._searxng_pool_urls is not None:
                    instance_urls = self._searxng_pool_urls
                    top_n = (
                        self._searxng_top_n
                        if self._searxng_top_n is not None
                        else 3
                    )
                else:
                    instance_urls = os.getenv("SEARXNG_URL")
                    try:
                        top_n = int(os.getenv("SEARXNG_TOP_N", "3"))
                    except (TypeError, ValueError):
                        top_n = 3
                instance = cls(
                    instance_url=os.getenv("SEARXNG_URL", "https://searx.party"),
                    instance_urls=instance_urls,
                    top_n=top_n,
                )
            else:
                api_key = _api_key_for(provider)
                if not api_key:
                    raise SearchError(
                        f"No API key configured for {provider.value} "
                        f"(set {self._env_var(provider)})",
                        provider=provider.value,
                    )
                instance = cls(api_key=api_key)
            self._instances[provider] = instance
            return instance

    @staticmethod
    def _env_var(provider: SearchProvider) -> str:
        return {
            SearchProvider.TAVILY: "TAVILY_API_KEY",
            SearchProvider.BRAVE: "BRAVE_API_KEY",
            SearchProvider.EXA: "EXA_API_KEY",
        }[provider]

    def _select_provider(
        self, request: Any, method: str
    ) -> SearchProvider:
        explicit = getattr(request, "provider", None)
        if explicit and explicit != SearchProvider.AUTO:
            if method not in _PROVIDER_CAPABILITIES.get(explicit, []):
                raise SearchError(
                    f"{explicit.value} does not support {method}",
                    provider=explicit.value,
                )
            return explicit

        # Auto mode: first available API-key provider that supports the method
        for provider in (
            SearchProvider.TAVILY,
            SearchProvider.BRAVE,
            SearchProvider.EXA,
        ):
            if _api_key_for(provider) and method in _PROVIDER_CAPABILITIES.get(
                provider, []
            ):
                return provider

        # Fallback to SearXNG if it supports the method
        if (
            _LLM_SEARCH_AVAILABLE
            and method in _PROVIDER_CAPABILITIES.get(SearchProvider.SEARXNG, [])
        ):
            return SearchProvider.SEARXNG

        raise SearchError(
            f"No provider with API key configured supports {method}. "
            "Set TAVILY_API_KEY, BRAVE_API_KEY, or EXA_API_KEY. "
            "SearXNG fallback is available for search, extract, answer, "
            "videos, images, news, places, crawl, map, research, "
            "research_status, highlights, and legal.",
        )

    async def _call_with_searx_fallback(
        self, method_name: str, request: Any, *args, **kwargs
    ):
        """Call a provider method with SearXNG fallback on SearchError.

        The selected provider is tried first. If it raises a
        ``SearchError`` and the call is not already against SearXNG,
        the request is retried through the SearXNG fallback provider
        (when it supports the method).
        """
        provider = self._select_provider(request, method_name)
        try:
            impl = await self._get_provider(provider)
            return await getattr(impl, method_name)(request, *args, **kwargs)
        except SearchError:
            if (
                provider != SearchProvider.SEARXNG
                and _LLM_SEARCH_AVAILABLE
                and method_name
                in _PROVIDER_CAPABILITIES.get(SearchProvider.SEARXNG, [])
            ):
                # Fall back to SearXNG
                impl = await self._get_provider(SearchProvider.SEARXNG)
                return await getattr(impl, method_name)(request, *args, **kwargs)
            raise

    # ------------------------------------------------------------------
    # Unified operations (each with SearXNG fallback)
    # ------------------------------------------------------------------

    async def search(self, request: SearchRequest) -> SearchResponse:
        return await self._call_with_searx_fallback("search", request)

    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        return await self._call_with_searx_fallback("extract", request)

    async def answer(self, request: Any) -> AnswerResponse:
        return await self._call_with_searx_fallback("answer", request)

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        return await self._call_with_searx_fallback("crawl", request)

    async def map(self, request: MapRequest) -> MapResponse:
        return await self._call_with_searx_fallback("map", request)

    async def videos(self, request: VideosRequest) -> VideosResponse:
        return await self._call_with_searx_fallback("videos", request)

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        return await self._call_with_searx_fallback("images", request)

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        return await self._call_with_searx_fallback("places", request)

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        return await self._call_with_searx_fallback("research", request)

    async def research_status(
        self, request: ResearchStatusRequest
    ) -> ResearchStatusResponse:
        return await self._call_with_searx_fallback(
            "research_status", request
        )

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        return await self._call_with_searx_fallback("highlights", request)

    async def news(self, request: NewsRequest) -> NewsResponse:
        return await self._call_with_searx_fallback("news", request)

    async def legal(self, request: LegalRequest) -> LegalResponse:
        return await self._call_with_searx_fallback("legal", request)

    async def close_all(self) -> None:
        for inst in self._instances.values():
            try:
                await inst.close()
            except Exception:
                pass


# Global router instance
router = ProviderRouter()
