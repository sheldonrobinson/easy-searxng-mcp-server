"""Tavily provider for the unified search API.

Implements Tavily's search, extract, crawl, map, and research endpoints.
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

TAVILY_BASE = "https://api.tavily.com"


class TavilyProvider(BaseProvider):
    """Tavily search provider."""

    provider_name = SearchProvider.TAVILY

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        if not api_key:
            raise SearchError(
                "Tavily API key is required",
                provider="tavily",
            )
        self._session: Optional[aiohttp.ClientSession] = None

    async def _session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.api_key}",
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
        async with session.post(f"{TAVILY_BASE}{path}", json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise SearchError(
                    f"Tavily API error ({resp.status}): {body[:200]}",
                    provider="tavily",
                )
            return await resp.json()

    async def _get(self, path: str) -> Dict[str, Any]:
        session = await self._session()
        async with session.get(f"{TAVILY_BASE}{path}") as resp:
            if resp.status != 200:
                body = await resp.text()
                raise SearchError(
                    f"Tavily API error ({resp.status}): {body[:200]}",
                    provider="tavily",
                )
            return await resp.json()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(self, request: SearchRequest) -> SearchResponse:
        payload: Dict[str, Any] = {
            "query": request.query,
            "max_results": request.max_results or 5,
            "search_depth": request.search_depth or "basic",
            "include_answer": request.include_answer,
            "include_raw_content": request.include_raw_content,
            "include_images": request.include_images,
            "include_domains": request.include_domains or [],
            "exclude_domains": request.exclude_domains or [],
            "auto_parameters": False,
        }
        if request.time_range:
            payload["time_range"] = request.time_range.value
        if request.country:
            payload["country"] = request.country
        if request.language:
            payload["language"] = request.language

        data = await self._post("/search", payload)

        results = []
        for item in data.get("results", [])[: request.max_results or 5]:
            results.append(
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("content", ""),
                    score=item.get("score"),
                    published_date=item.get("published_date"),
                    provider="tavily",
                    image=item.get("image"),
                )
            )

        return SearchResponse(
            query=request.query,
            answer=data.get("answer"),
            results=results,
            images=data.get("images", []) if request.include_images else [],
            provider="tavily",
            total_results=data.get("total_results"),
        )

    # ------------------------------------------------------------------
    # Extract
    # ------------------------------------------------------------------

    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        payload: Dict[str, Any] = {
            "urls": request.urls,
            "include_images": request.include_images,
        }
        data = await self._post("/extract", payload)

        results = []
        for item in data.get("results", []):
            results.append(
                {
                    "url": item.get("url", ""),
                    "title": item.get("title"),
                    "content": item.get("content", ""),
                    "images": item.get("images", []),
                    "provider": "tavily",
                }
            )

        return ExtractResponse(results=results, provider="tavily")

    # ------------------------------------------------------------------
    # Crawl
    # ------------------------------------------------------------------

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        payload: Dict[str, Any] = {
            "url": request.url,
            "max_depth": request.max_depth or 2,
            "max_breadth": request.max_breadth or 10,
            "include_images": request.include_images,
        }
        data = await self._post("/crawl", payload)

        results = []
        for item in data.get("results", []):
            results.append(
                {
                    "url": item.get("url", ""),
                    "title": item.get("title"),
                    "content": item.get("content", ""),
                    "images": item.get("images", []),
                    "provider": "tavily",
                }
            )

        return CrawlResponse(url=request.url, results=results, provider="tavily")

    # ------------------------------------------------------------------
    # Map
    # ------------------------------------------------------------------

    async def map(self, request: MapRequest) -> MapResponse:
        payload: Dict[str, Any] = {
            "url": request.url,
            "max_depth": request.max_depth or 2,
        }
        data = await self._post("/map", payload)
        return MapResponse(
            url=request.url,
            urls=data.get("urls", []),
            provider="tavily",
        )

    # ------------------------------------------------------------------
    # Answer (Tavily via include_answer on search)
    # ------------------------------------------------------------------

    async def answer(self, request: Any) -> AnswerResponse:
        from ..types import AnswerRequest

        req: AnswerRequest = request
        search_req = SearchRequest(
            query=req.query,
            max_results=req.max_results,
            language=req.language,
            country=req.country,
            include_answer=True,
            search_depth="advanced",
        )
        search_resp = await self.search(search_req)
        return AnswerResponse(
            query=req.query,
            answer=search_resp.answer or "",
            sources=search_resp.results,
            provider="tavily",
        )

    # ------------------------------------------------------------------
    # Research (Tavily async research task)
    # ------------------------------------------------------------------

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        payload: Dict[str, Any] = {
            "query": request.query,
            "max_results": request.max_results or 5,
            "search_depth": request.search_depth or "advanced",
        }
        data = await self._post("/research", payload)
        return ResearchResponse(
            query=request.query,
            task_id=data.get("task_id", ""),
            status=data.get("status", "pending"),
            provider="tavily",
        )

    # ------------------------------------------------------------------
    # Research Status (Tavily GET /research/{task_id})
    # ------------------------------------------------------------------

    async def research_status(self, request: ResearchStatusRequest) -> ResearchStatusResponse:
        data = await self._get(f"/research/{request.task_id}")
        return ResearchStatusResponse(
            task_id=request.task_id,
            status=data.get("status", "pending"),
            answer=data.get("answer"),
            results=[
                self.to_result_item(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("content", ""),
                    score=item.get("score"),
                    published_date=item.get("published_date"),
                    provider="tavily",
                    image=item.get("image"),
                )
                for item in data.get("results", [])
            ],
            provider="tavily",
        )

    # ------------------------------------------------------------------
    # Unsupported capabilities
    # ------------------------------------------------------------------

    async def videos(self, request: VideosRequest) -> VideosResponse:
        raise SearchError(
            "Tavily does not support video search",
            provider="tavily",
        )

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        raise SearchError(
            "Tavily does not support image search",
            provider="tavily",
        )

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        raise SearchError(
            "Tavily does not support place search",
            provider="tavily",
        )

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        raise SearchError(
            "Tavily does not support highlights/llm-context",
            provider="tavily",
        )

    async def news(self, request: NewsRequest) -> NewsResponse:
        raise SearchError(
            "Tavily does not support news search",
            provider="tavily",
        )

    async def legal(self, request: LegalRequest) -> LegalResponse:
        raise SearchError(
            "Tavily does not support legal records search",
            provider="tavily",
        )
