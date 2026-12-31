"""Brave Search provider for the unified search API.

Implements Brave's web search, llm/context, answers, videos, images,
places, and news endpoints using GET query parameters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import aiohttp

from ..provider import BaseProvider, SearchError
from ..types import (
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
    VideosRequest,
    VideosResponse,
)

BRAVE_BASE = "https://api.search.brave.com/res/v1"


class BraveProvider(BaseProvider):
    """Brave Search provider."""

    provider_name = SearchProvider.BRAVE

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        if not api_key:
            raise SearchError(
                "Brave Search API key is required",
                provider="brave",
            )
        self._session: Optional[aiohttp.ClientSession] = None

    async def _session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "X-Subscription-Token": self.api_key,
                    "Accept": "application/json",
                },
                timeout=aiohttp.ClientTimeout(total=30),
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        session = await self._session()
        clean_params = {k: v for k, v in params.items() if v is not None}
        async with session.get(f"{BRAVE_BASE}{path}", params=clean_params) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise SearchError(
                    f"Brave API error ({resp.status}): {body[:200]}",
                    provider="brave",
                )
            return await resp.json()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(self, request: SearchRequest) -> SearchResponse:
        params: Dict[str, Any] = {
            "q": request.query,
            "count": request.max_results or 5,
        }
        if request.country:
            params["country"] = request.country
        if request.language:
            params["search_lang"] = request.language
        if request.time_range:
            tr_map = {
                "day": "pd",
                "week": "pw",
                "month": "pm",
                "year": "py",
            }
            params["freshness"] = tr_map.get(request.time_range)
        if request.include_domains:
            params["result_filter"] = "site:" + " OR site:".join(request.include_domains)
        if request.exclude_domains:
            params["result_filter"] = "-site:" + " OR -site:".join(request.exclude_domains)

        data = await self._get("/web/search", params)

        results = []
        for item in data.get("web", {}).get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    published_date=item.get("age"),
                    provider="brave",
                )
            )

        return SearchResponse(
            query=request.query,
            answer=data.get("answer", {}).get("text") if data.get("answer") else None,
            results=results,
            images=[],
            provider="brave",
            total_results=data.get("web", {}).get("total_results"),
        )

    # ------------------------------------------------------------------
    # Answer
    # ------------------------------------------------------------------

    async def answer(self, request: Any) -> AnswerResponse:
        from ..types import AnswerRequest

        req: AnswerRequest = request
        params: Dict[str, Any] = {
            "q": req.query,
            "count": req.max_results or 5,
        }
        if req.country:
            params["country"] = req.country
        if req.language:
            params["search_lang"] = req.language

        data = await self._get("/answers", params)

        sources = []
        for item in data.get("results", [])[: req.max_results or 5]:
            sources.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    provider="brave",
                )
            )

        return AnswerResponse(
            query=req.query,
            answer=data.get("answer", ""),
            sources=sources,
            provider="brave",
        )

    # ------------------------------------------------------------------
    # LLM Context / Highlights (Brave GET /llm/context)
    # ------------------------------------------------------------------

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        """Brave LLM Context endpoint returns rich, citation-ready context
        for URLs or a query, suitable for feeding into an LLM."""
        params: Dict[str, Any] = {}
        if request.query:
            params["q"] = request.query
        if request.urls:
            params["urls"] = ",".join(request.urls)
        if request.max_results:
            params["count"] = request.max_results

        data = await self._get("/llm/context", params)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    provider="brave",
                )
            )

        context_parts = []
        for item in data.get("results", []):
            ctx = item.get("title", "")
            if item.get("description"):
                ctx += ": " + item["description"]
            context_parts.append(ctx)

        return HighlightsResponse(
            query=request.query,
            results=results,
            context="\n".join(context_parts) if context_parts else None,
            provider="brave",
        )

    # ------------------------------------------------------------------
    # News (Brave GET /news/search)
    # ------------------------------------------------------------------

    async def news(self, request: NewsRequest) -> NewsResponse:
        params: Dict[str, Any] = {
            "q": request.query,
            "count": request.max_results or 5,
        }
        if request.country:
            params["country"] = request.country
        if request.language:
            params["search_lang"] = request.language
        if request.time_range:
            tr_map = {
                "day": "pd",
                "week": "pw",
                "month": "pm",
                "year": "py",
            }
            params["freshness"] = tr_map.get(request.time_range)

        data = await self._get("/news/search", params)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    published_date=item.get("age"),
                    provider="brave",
                )
            )

        return NewsResponse(
            query=request.query,
            results=results,
            provider="brave",
            total_results=data.get("total_results"),
        )

    # ------------------------------------------------------------------
    # Extract (Brave doesn't have a dedicated extract endpoint)
    # ------------------------------------------------------------------

    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        raise SearchError(
            "Brave does not support page extraction; use Tavily or Exa for extract",
            provider="brave",
        )

    # ------------------------------------------------------------------
    # Videos
    # ------------------------------------------------------------------

    async def videos(self, request: VideosRequest) -> VideosResponse:
        params: Dict[str, Any] = {
            "q": request.query,
            "count": request.count or 10,
            "offset": request.offset or 0,
        }
        if request.country:
            params["country"] = request.country
        if request.search_lang:
            params["search_lang"] = request.search_lang
        if request.freshness:
            params["freshness"] = request.freshness

        data = await self._get("/videos/search", params)

        results = []
        for item in data.get("results", []):
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    provider="brave",
                )
            )

        return VideosResponse(query=request.query, results=results, provider="brave")

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        params: Dict[str, Any] = {
            "q": request.query,
            "count": request.count or 10,
            "offset": request.offset or 0,
        }
        if request.country:
            params["country"] = request.country
        if request.search_lang:
            params["search_lang"] = request.search_lang
        if request.safesearch:
            params["safesearch"] = request.safesearch

        data = await self._get("/images/search", params)

        results = []
        for item in data.get("results", []):
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    image=item.get("thumbnail"),
                    provider="brave",
                )
            )

        return ImagesResponse(query=request.query, results=results, provider="brave")

    # ------------------------------------------------------------------
    # Places
    # ------------------------------------------------------------------

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        params: Dict[str, Any] = {
            "q": request.query,
            "count": request.count or 10,
        }
        if request.latitude is not None and request.longitude is not None:
            params["latitude"] = request.latitude
            params["longitude"] = request.longitude
        if request.location:
            params["location"] = request.location
        if request.radius:
            params["radius"] = request.radius
        if request.categories:
            params["categories"] = ",".join(request.categories)

        data = await self._get("/local/place_search", params)

        results = []
        for item in data.get("results", []):
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    provider="brave",
                )
            )

        return PlacesResponse(query=request.query, results=results, provider="brave")

    # ------------------------------------------------------------------
    # Unsupported capabilities
    # ------------------------------------------------------------------

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        raise SearchError(
            "Brave does not support crawl",
            provider="brave",
        )

    async def map(self, request: MapRequest) -> MapResponse:
        raise SearchError(
            "Brave does not support map",
            provider="brave",
        )

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        raise SearchError(
            "Brave does not support research/deep-search tasks",
            provider="brave",
        )

    async def research_status(self, request: ResearchStatusRequest) -> ResearchStatusResponse:
        raise SearchError(
            "Brave does not support research task status",
            provider="brave",
        )

    async def legal(self, request: LegalRequest) -> LegalResponse:
        raise SearchError(
            "Brave does not support legal records search",
            provider="brave",
        )
