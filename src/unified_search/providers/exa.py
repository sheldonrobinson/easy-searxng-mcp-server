"""Exa provider for the unified search API.

Implements Exa's search, contents, answer, deep-search, highlights,
news, and legal endpoints.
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

EXA_BASE = "https://api.exa.ai"


class ExaProvider(BaseProvider):
    """Exa search provider."""

    provider_name = SearchProvider.EXA

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        if not api_key:
            raise SearchError(
                "Exa API key is required",
                provider="exa",
            )
        self._session: Optional[aiohttp.ClientSession] = None

    async def _session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "x-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                timeout=aiohttp.ClientTimeout(total=30),
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        session = await self._session()
        async with session.post(f"{EXA_BASE}{path}", json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise SearchError(
                    f"Exa API error ({resp.status}): {body[:200]}",
                    provider="exa",
                )
            return await resp.json()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(self, request: SearchRequest) -> SearchResponse:
        payload: Dict[str, Any] = {
            "query": request.query,
            "numResults": request.max_results or 5,
            "type": request.search_type or "auto",
            "useAutoprompt": True,
        }
        if request.include_domains:
            payload["includeDomains"] = request.include_domains
        if request.exclude_domains:
            payload["excludeDomains"] = request.exclude_domains
        if request.include_answer:
            payload["includeSummary"] = True
        if request.include_images:
            payload["highlights"] = True

        data = await self._post("/search", payload)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("text", ""),
                    score=item.get("score"),
                    published_date=item.get("publishedDate"),
                    provider="exa",
                )
            )

        return SearchResponse(
            query=request.query,
            answer=None,
            results=results,
            images=[],
            provider="exa",
        )

    # ------------------------------------------------------------------
    # Contents (Exa's page extraction)
    # ------------------------------------------------------------------

    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        payload: Dict[str, Any] = {
            "ids": request.urls,
            "text": request.include_raw_content,
        }
        data = await self._post("/contents", payload)

        results = []
        for item in data.get("results", []):
            results.append(
                {
                    "url": item.get("url", ""),
                    "title": item.get("title"),
                    "content": item.get("text", ""),
                    "images": [],
                    "provider": "exa",
                }
            )

        return ExtractResponse(results=results, provider="exa")

    # ------------------------------------------------------------------
    # Answer
    # ------------------------------------------------------------------

    async def answer(self, request: Any) -> AnswerResponse:
        from ..types import AnswerRequest

        req: AnswerRequest = request
        payload: Dict[str, Any] = {
            "query": req.query,
            "numResults": req.max_results or 5,
        }
        data = await self._post("/answer", payload)

        sources = []
        for item in data.get("results", [])[: req.max_results or 5]:
            sources.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("text", ""),
                    provider="exa",
                )
            )

        return AnswerResponse(
            query=req.query,
            answer=data.get("answer", ""),
            sources=sources,
            provider="exa",
        )

    # ------------------------------------------------------------------
    # Deep Search / Research (Exa search with neural + autoprompt)
    # ------------------------------------------------------------------

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        """Exa deep-search: search with type=neural and useAutoprompt=true
        for comprehensive, multi-step research results."""
        payload: Dict[str, Any] = {
            "query": request.query,
            "numResults": request.max_results or 5,
            "type": "neural",
            "useAutoprompt": True,
        }
        if request.include_domains if hasattr(request, 'include_domains') else False:
            pass
        data = await self._post("/search", payload)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("text", ""),
                    score=item.get("score"),
                    published_date=item.get("publishedDate"),
                    provider="exa",
                )
            )

        return ResearchResponse(
            query=request.query,
            task_id=data.get("requestId", ""),
            status="completed",
            answer=None,
            results=results,
            provider="exa",
        )

    # ------------------------------------------------------------------
    # Highlights (Exa highlights via search with highlights=true)
    # ------------------------------------------------------------------

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        """Exa highlights: returns highlighted snippets from search results,
        consolidated with Brave.llm-context."""
        payload: Dict[str, Any] = {
            "query": request.query or "",
            "numResults": request.max_results or 5,
            "highlights": True,
            "useAutoprompt": True,
        }
        data = await self._post("/search", payload)

        results = []
        context_parts = []
        for item in data.get("results", [])[: request.max_results or 5]:
            highlights = item.get("highlights", [])
            content = " ".join(highlights) if highlights else item.get("text", "")
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=content,
                    provider="exa",
                )
            )
            if item.get("title"):
                context_parts.append(item["title"])
            if content:
                context_parts.append(content)

        return HighlightsResponse(
            query=request.query,
            results=results,
            context="\n".join(context_parts) if context_parts else None,
            provider="exa",
        )

    # ------------------------------------------------------------------
    # News (Exa news search)
    # ------------------------------------------------------------------

    async def news(self, request: NewsRequest) -> NewsResponse:
        """Exa news: search filtered to news sources."""
        payload: Dict[str, Any] = {
            "query": request.query,
            "numResults": request.max_results or 5,
            "type": "news",
            "useAutoprompt": True,
        }
        if request.include_domains if hasattr(request, 'include_domains') else False:
            pass
        data = await self._post("/search", payload)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("text", ""),
                    published_date=item.get("publishedDate"),
                    provider="exa",
                )
            )

        return NewsResponse(
            query=request.query,
            results=results,
            provider="exa",
            total_results=data.get("totalResults"),
        )

    # ------------------------------------------------------------------
    # Legal & Public Records (Exa legal search)
    # ------------------------------------------------------------------

    async def legal(self, request: LegalRequest) -> LegalResponse:
        """Exa legal & public records: search filtered to legal domains."""
        payload: Dict[str, Any] = {
            "query": request.query,
            "numResults": request.max_results or 5,
            "type": "legal",
            "useAutoprompt": True,
        }
        data = await self._post("/search", payload)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("text", ""),
                    published_date=item.get("publishedDate"),
                    provider="exa",
                )
            )

        return LegalResponse(
            query=request.query,
            results=results,
            provider="exa",
        )

    # ------------------------------------------------------------------
    # Unsupported capabilities
    # ------------------------------------------------------------------

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        raise SearchError(
            "Exa does not support crawl",
            provider="exa",
        )

    async def map(self, request: MapRequest) -> MapResponse:
        raise SearchError(
            "Exa does not support map",
            provider="exa",
        )

    async def videos(self, request: VideosRequest) -> VideosResponse:
        raise SearchError(
            "Exa does not support video search",
            provider="exa",
        )

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        raise SearchError(
            "Exa does not support image search",
            provider="exa",
        )

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        raise SearchError(
            "Exa does not support place search",
            provider="exa",
        )

    async def research_status(self, request: ResearchStatusRequest) -> ResearchStatusResponse:
        raise SearchError(
            "Exa does not support research task status polling",
            provider="exa",
        )
