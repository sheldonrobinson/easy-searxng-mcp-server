"""Abstract base class for unified search providers.

Each provider implements the same unified interface, translating between
the provider's native API and the common request/response types defined in
``types.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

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


class BaseProvider(ABC):
    """Abstract base for a unified search provider."""

    provider_name: SearchProvider

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        self.api_key = api_key
        self.config = kwargs

    # ------------------------------------------------------------------
    # Core capabilities (abstract)
    # ------------------------------------------------------------------

    @abstractmethod
    async def search(self, request: SearchRequest) -> SearchResponse:
        """Unified web search."""

    @abstractmethod
    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        """Unified page content extraction."""

    @abstractmethod
    async def answer(self, request: Any) -> AnswerResponse:
        """Unified question answering with citations."""

    # ------------------------------------------------------------------
    # Deep research (Tavily.research = Exa.deep-search)
    # ------------------------------------------------------------------

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        raise SearchError(
            f"{self.provider_name} does not support research/deep-search",
            provider=self.provider_name,
        )

    async def research_status(self, request: ResearchStatusRequest) -> ResearchStatusResponse:
        raise SearchError(
            f"{self.provider_name} does not support research task status",
            provider=self.provider_name,
        )

    # ------------------------------------------------------------------
    # Highlights / LLM context (Brave.llm-context = Exa.highlights)
    # ------------------------------------------------------------------

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        raise SearchError(
            f"{self.provider_name} does not support highlights/llm-context",
            provider=self.provider_name,
        )

    # ------------------------------------------------------------------
    # News (Brave.news = Exa.news)
    # ------------------------------------------------------------------

    async def news(self, request: NewsRequest) -> NewsResponse:
        raise SearchError(
            f"{self.provider_name} does not support news search",
            provider=self.provider_name,
        )

    # ------------------------------------------------------------------
    # Legal & public records (Exa only)
    # ------------------------------------------------------------------

    async def legal(self, request: LegalRequest) -> LegalResponse:
        raise SearchError(
            f"{self.provider_name} does not support legal records search",
            provider=self.provider_name,
        )

    # ------------------------------------------------------------------
    # Optional capabilities (raise NotImplementedError when unsupported)
    # ------------------------------------------------------------------

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        raise SearchError(
            f"{self.provider_name} does not support crawl",
            provider=self.provider_name,
        )

    async def map(self, request: MapRequest) -> MapResponse:
        raise SearchError(
            f"{self.provider_name} does not support map",
            provider=self.provider_name,
        )

    async def videos(self, request: VideosRequest) -> VideosResponse:
        raise SearchError(
            f"{self.provider_name} does not support video search",
            provider=self.provider_name,
        )

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        raise SearchError(
            f"{self.provider_name} does not support image search",
            provider=self.provider_name,
        )

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        raise SearchError(
            f"{self.provider_name} does not support place search",
            provider=self.provider_name,
        )

    # ------------------------------------------------------------------
    # Helper: convert provider-native results to unified SearchResultItem
    # ------------------------------------------------------------------

    @staticmethod
    def to_result_item(
        title: str = "",
        url: str = "",
        content: str = "",
        score: Optional[float] = None,
        published_date: Optional[str] = None,
        provider: Optional[str] = None,
        image: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "title": title or "",
            "url": url or "",
            "content": content or "",
            "score": score,
            "published_date": published_date,
            "provider": provider,
            "image": image,
        }
