"""SearXNG provider for the unified search API.

Wraps the LLM search adapter (SearXNG backend) to provide unified search,
video, image, news, place, extract, and answer results as a fallback when
Tavily/Brave/Exa are unavailable or unconfigured.

Additionally, the following capabilities are implemented with LLM
assistance. The inference backend is selected once per process (see
``common.inference``): when ``OPENAI_API_KEY`` is set and usable, LLM
assistance runs on OpenAI Chat Completions (default model
``gpt-6-luna``; override with ``INFERENCE_MODEL``); otherwise the
optional local CTranslate2 model is used (selected per profile:
lite=jncraton/SmolLM2-135M-Instruct-ct2-int8, pro=jncraton/Qwen3.5-0.8B-ct2-int8,
ultra=jncraton/Qwen3.5-4B-ct2-int8; override with INFERENCE_MODEL).
Set ``INFERENCE_PROVIDER=openai|local`` to force a backend:

* ``crawl``      - Fetch pages and use LLM to extract/summarize content
* ``map``        - Discover site structure and use LLM to organize URLs
* ``research``   - Multi-step search + LLM synthesis of findings
* ``research_status`` - Poll research task status
* ``highlights`` - LLM-generated highlights/context from search results
* ``legal``      - LLM-assisted legal document search and summarization

SearXNG does not require an API key; it is powered by the
``SEARXNG_URL`` environment variable (default: https://searx.party).

SearXNG engine categories (see https://github.com/searxng/searxng/tree/master/searx/engines):
  general  -> web search
  news     -> news search
  images   -> image search
  videos   -> video search
  maps     -> place/local search
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

from common.inference import get_inference_provider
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

# Import the LLM search adapter (SearXNG backend) lazily to avoid
# pulling in the onnxruntime stack at module load time.
try:
    from llm_search.adapter import SearXAdapter, HttpSearchAdapter, SearchParameters, SearchQuery
    _LLM_SEARCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    SearXAdapter = None
    HttpSearchAdapter = None
    SearchParameters = None
    SearchQuery = None
    _LLM_SEARCH_AVAILABLE = False

# In-memory research task store (task_id -> task state)
_research_tasks: Dict[str, Dict[str, Any]] = {}
_research_tasks_lock = asyncio.Lock()
_RESEARCH_TASK_TTL = 3600  # seconds; tasks older than this are purged


async def _cleanup_research_tasks():
    """Remove completed/failed research tasks older than the TTL."""
    now = time.time()
    async with _research_tasks_lock:
        expired = [
            tid for tid, task in _research_tasks.items()
            if task.get("status") in ("completed", "failed")
            and now - task.get("created_at", 0) > _RESEARCH_TASK_TTL
        ]
        for tid in expired:
            del _research_tasks[tid]


async def _llm_generate(prompt: str, max_tokens: int = 512) -> str:
    """Generate text using the active inference provider.

    Backend selection (see ``common.inference``): OpenAI Chat Completions
    (default model ``gpt-6-luna``) when ``OPENAI_API_KEY`` is set and
    usable, otherwise the local CTranslate2 model (TeapotLLM). Sampling is
    left to the active backend's defaults; call sites should not hard-code
    sampling parameters.
    """
    llm = get_inference_provider()
    if llm is None:
        raise SearchError(
            "No inference backend is available. Set OPENAI_API_KEY to a key "
            "with access to the configured INFERENCE_MODEL "
            "(default gpt-6-luna), or "
            "install the local LLM extras (pip install "
            "easy-searxng-mcp-server[llm]).",
            provider="searxng",
        )
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, llm.generate, prompt, max_tokens
    )


def _extract_links(html: str, base_url: str, max_links: int = 50) -> List[str]:
    """Extract hyperlinks from HTML content, resolved against base_url."""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        links: List[str] = []
        for tag in soup.find_all("a", href=True):
            href = tag["href"].strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue
            absolute = urljoin(base_url, href)
            parsed = urlparse(absolute)
            if parsed.scheme not in ("http", "https"):
                continue
            # Strip fragment
            absolute = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            if parsed.query:
                absolute += f"?{parsed.query}"
            if absolute not in links:
                links.append(absolute)
            if len(links) >= max_links:
                break
        return links
    except Exception:
        return []


def _clean_text(text: str, max_chars: int = 4000) -> str:
    """Truncate and clean text for LLM context."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text


class SearxProvider(BaseProvider):
    """SearXNG search provider.

    Acts as a fallback backend for the unified search API when no
    API-key provider (Tavily / Brave / Exa) is configured or when all
    such providers fail. Supports web search, video search, image
    search, and news search via SearXNG categories.

    LLM-assisted capabilities (require ctranslate2 + huggingface-hub):
    crawl, map, research, research_status, highlights, legal.
    """

    provider_name = SearchProvider.SEARXNG

    # How long a pool member is skipped after a failure (rate limit, bot
    # limiter, service denial, ...) before it is eligible again.
    _INSTANCE_COOLDOWN = 30.0

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        # SearXNG does not require an API key.
        instance_url = kwargs.get("instance_url") or "https://searx.party"
        # Pool of SearXNG instances (comma-separated string or pre-split
        # list), trimmed to top_n. Used for failover on 429 / bot-limiter /
        # service-denial and for round-robin load balancing across
        # simultaneous requests.
        raw_urls = kwargs.get("instance_urls") or instance_url
        if isinstance(raw_urls, (list, tuple)):
            urls = [str(u).strip() for u in raw_urls if str(u).strip()]
        else:
            urls = [u.strip() for u in str(raw_urls).split(",") if u.strip()]
        try:
            top_n = int(kwargs.get("top_n") or os.getenv("SEARXNG_TOP_N", "3"))
        except (TypeError, ValueError):
            top_n = 3
        top_n = max(1, top_n)
        if not urls:
            urls = ["https://searx.party"]
        self._pool_urls: List[str] = urls[:top_n]
        self._adapters: Dict[str, SearXAdapter] = {}
        self._failed_until: Dict[str, float] = {}
        self._rr_index = 0
        self._lock = asyncio.Lock()

    async def _pick_adapter(self) -> tuple[str, SearXAdapter]:
        """Round-robin pick a healthy pool member and its adapter.

        Members in cooldown (recently rate-limited / blocked) are skipped;
        if every member is cooling down the cooldowns are cleared so the
        pool never stalls.
        """
        if not _LLM_SEARCH_AVAILABLE:
            raise SearchError(
                "SearXNG backend is not available", provider="searxng",
            )
        now = time.time()
        n = len(self._pool_urls)
        url = None
        for _ in range(n):
            candidate = self._pool_urls[self._rr_index % n]
            self._rr_index += 1
            if now > self._failed_until.get(candidate, 0.0):
                url = candidate
                break
        if url is None:
            # Every member is in cooldown; clear cooldowns and round-robin.
            self._failed_until.clear()
            url = self._pool_urls[self._rr_index % n]
            self._rr_index += 1
        if url not in self._adapters:
            self._adapters[url] = SearXAdapter(instance_url=url)
        return url, self._adapters[url]

    def _mark_failed(self, url: str) -> None:
        """Record that ``url`` failed so it is skipped during cooldown."""
        self._failed_until[url] = time.time() + self._INSTANCE_COOLDOWN

    async def _call_adapter(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Call an adapter method on a pool instance with failover.

        Picks a pool member round-robin and invokes ``method_name`` on its
        adapter. On ``SearchError`` (HTTP 429 rate limit, bot-limiter
        throttling, service denial, connection failure) the member is
        marked failed and the next member is tried, until the pool is
        exhausted. This gives both failover and round-robin load balancing.
        """
        last_err: Optional[Exception] = None
        for _ in range(len(self._pool_urls)):
            url, adapter = await self._pick_adapter()
            try:
                return await getattr(adapter, method_name)(*args, **kwargs)
            except SearchError as exc:
                self._mark_failed(url)
                last_err = exc
        raise last_err or SearchError(
            "All SearXNG instances in pool failed", provider="searxng",
        )

    async def close(self) -> None:
        async with self._lock:
            for adapter in self._adapters.values():
                searxng_adapter = getattr(adapter, "_searxng_adapter", None)
                if searxng_adapter is not None:
                    try:
                        await searxng_adapter.close()
                    except Exception:
                        pass
            self._adapters.clear()
            self._failed_until.clear()

    # ------------------------------------------------------------------
    # Search (SearXNG categories=general)
    # ------------------------------------------------------------------

    async def search(self, request: SearchRequest) -> SearchResponse:
        results = await self._call_adapter(
            "unified_search",
            request.query,
            max_results=request.max_results or 5,
            language=request.language,
            time_range=request.time_range.value if request.time_range else None,
        )

        return SearchResponse(
            query=request.query,
            answer=None,
            results=[
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in results
            ],
            images=[],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Videos (SearXNG categories=videos)
    # ------------------------------------------------------------------

    async def videos(self, request: VideosRequest) -> VideosResponse:
        results = await self._call_adapter(
            "unified_videos",
            request.query,
            max_results=request.count or 10,
            language=request.search_lang,
            time_range=request.freshness,
        )

        return VideosResponse(
            query=request.query,
            results=[
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Images (SearXNG categories=images)
    # ------------------------------------------------------------------

    async def images(self, request: ImagesRequest) -> ImagesResponse:
        results = await self._call_adapter(
            "unified_images",
            request.query,
            max_results=request.count or 10,
            language=request.search_lang,
        )

        return ImagesResponse(
            query=request.query,
            results=[
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # News (SearXNG categories=news)
    # ------------------------------------------------------------------

    async def news(self, request: NewsRequest) -> NewsResponse:
        results = await self._call_adapter(
            "unified_news",
            request.query,
            max_results=request.max_results or 5,
            language=request.language,
            time_range=request.time_range.value if request.time_range else None,
        )

        return NewsResponse(
            query=request.query,
            results=[
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Places (SearXNG categories=maps)
    # ------------------------------------------------------------------

    async def places(self, request: PlacesRequest) -> PlacesResponse:
        results = await self._call_adapter(
            "unified_places",
            request.query,
            max_results=request.count or 10,
        )

        return PlacesResponse(
            query=request.query,
            results=[
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Extract (page content fetching)
    # ------------------------------------------------------------------

    async def extract(self, request: ExtractRequest) -> ExtractResponse:
        results = await self._call_adapter(
            "unified_extract",
            request.urls,
            include_raw_content=request.include_raw_content,
        )

        return ExtractResponse(
            results=[
                {
                    "url": r.get("url", ""),
                    "title": r.get("title"),
                    "content": r.get("content", ""),
                    "images": [],
                    "provider": "searxng",
                }
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Answer (synthesized from SearXNG search results)
    # ------------------------------------------------------------------

    async def answer(self, request: Any) -> AnswerResponse:
        from ..types import AnswerRequest

        req: AnswerRequest = request
        answer_data = await self._call_adapter(
            "unified_answer",
            req.query,
            max_results=req.max_results or 5,
            language=req.language,
        )

        return AnswerResponse(
            query=req.query,
            answer=answer_data.get("answer", ""),
            sources=[
                self.to_result_item(
                    title=s.get("title", ""),
                    url=s.get("url", ""),
                    content=s.get("content", ""),
                    provider="searxng",
                )
                for s in answer_data.get("sources", [])
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Crawl (LLM-assisted: fetch pages + LLM summarization)
    # ------------------------------------------------------------------

    async def crawl(self, request: CrawlRequest) -> CrawlResponse:
        """Crawl a website starting from ``request.url``.

        Fetches pages up to ``max_depth`` and ``max_breadth``, uses the
        the inference LLM to summarize each page's content, and returns a
        CrawlResponse with the summarized results.
        """
        start_url = request.url
        max_depth = request.max_depth or 2
        max_breadth = request.max_breadth or 10
        visited: set[str] = set()
        to_visit: List[tuple[str, int]] = [(start_url, 0)]
        results: List[Dict[str, Any]] = []
        llm = get_inference_provider()

        while to_visit and len(results) < max_breadth:
            current_url, depth = to_visit.pop(0)
            if current_url in visited or depth > max_depth:
                continue
            visited.add(current_url)

            # Raw HTML is needed for link discovery at deeper levels.
            # Fails over across the SearXNG instance pool on 429 /
            # bot-limiter / service-denial errors.
            content = await self._call_adapter(
                "unified_extract",
                [current_url],
                include_raw_content=True,
            )
            if not content:
                continue
            page = content[0]
            page_text = page.get("content", "")

            # LLM-summarize the page content if available
            summary = ""
            if llm is not None and page_text:
                try:
                    summary = await _llm_generate(
                        (
                            "Summarize the following web page content in 2-3 "
                            f"sentences, focusing on the main topic and key "
                            f"information.\n\nURL: {current_url}\n\n"
                            f"Content:\n{_clean_text(page_text, 3000)}"
                        ),
                        max_tokens=256,
                    )
                except Exception:
                    summary = page_text[:500]

            results.append(
                {
                    "url": current_url,
                    "title": page.get("title") or current_url,
                    "content": summary or page_text[:1000],
                    "images": [],
                    "provider": "searxng",
                }
            )

            # Discover links for next depth level
            if depth < max_depth and len(results) < max_breadth:
                try:
                    raw = page.get("_raw_html", "")
                    links = _extract_links(raw, current_url) if raw else []
                    for link in links:
                        if link not in visited and len(to_visit) < max_breadth * 2:
                            to_visit.append((link, depth + 1))
                except Exception:
                    pass

        return CrawlResponse(
            url=start_url,
            results=[
                {
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                    "content": r.get("content", ""),
                    "images": r.get("images", []),
                    "provider": "searxng",
                }
                for r in results
            ],
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Map (LLM-assisted: discover site structure + LLM organization)
    # ------------------------------------------------------------------

    async def map(self, request: MapRequest) -> MapResponse:
        """Map a website's URL structure.

        Fetches the starting page, extracts links up to ``max_depth``,
        and uses the inference LLM to organize the discovered URLs into a
        hierarchical sitemap.
        """
        start_url = request.url
        max_depth = request.max_depth or 2

        visited: set[str] = set()
        to_visit: List[tuple[str, int]] = [(start_url, 0)]
        all_urls: List[str] = []
        llm = get_inference_provider()

        async with __import__("aiohttp").ClientSession(
            timeout=__import__("aiohttp").ClientTimeout(total=30)
        ) as session:
            while to_visit:
                current_url, depth = to_visit.pop(0)
                if current_url in visited or depth > max_depth:
                    continue
                visited.add(current_url)
                all_urls.append(current_url)

                if depth < max_depth:
                    try:
                        async with session.get(
                            current_url,
                            timeout=__import__("aiohttp").ClientTimeout(total=15),
                            headers={"User-Agent": "Mozilla/5.0"},
                        ) as resp:
                            if resp.status == 200:
                                html = await resp.text()
                                links = _extract_links(html, current_url)
                                for link in links:
                                    if link not in visited:
                                        to_visit.append((link, depth + 1))
                    except Exception:
                        pass

        # Use LLM to organize URLs into a hierarchical structure
        organized_urls: List[str] = []
        if llm is not None and all_urls:
            try:
                url_list = "\n".join(all_urls[:100])
                organization = await _llm_generate(
                    (
                        "Organize the following URLs from a website into a "
                        "logical hierarchical sitemap. Group related URLs "
                        "together and list them one per line, preserving the "
                        "original URLs exactly.\n\nURLs:\n"
                        f"{url_list}"
                    ),
                    max_tokens=512,
                )
                for line in organization.splitlines():
                    line = line.strip()
                    if line and (line.startswith("http") or line.startswith("/")):
                        organized_urls.append(line)
            except Exception:
                organized_urls = all_urls

        if not organized_urls:
            organized_urls = all_urls

        return MapResponse(
            url=start_url,
            urls=organized_urls,
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Research (LLM-assisted: multi-step search + LLM synthesis)
    # ------------------------------------------------------------------

    async def research(self, request: ResearchRequest) -> ResearchResponse:
        """Create an asynchronous multi-step research task.

        Performs multiple SearXNG searches with different query angles,
        fetches top results, and uses the inference LLM to synthesize findings
        into a comprehensive research report. Returns a task_id for polling
        via ``research_status``.
        """
        await _cleanup_research_tasks()
        task_id = f"searxng_research_{uuid.uuid4().hex[:12]}"
        llm = get_inference_provider()

        # Initialize task state
        async with _research_tasks_lock:
            _research_tasks[task_id] = {
                "status": "in_progress",
                "query": request.query,
                "answer": None,
                "results": [],
                "provider": "searxng",
                "created_at": time.time(),
            }

        # Run research asynchronously (fire and forget; status polled separately)
        task = asyncio.create_task(self._run_research(task_id, request, llm))
        task.add_done_callback(self._research_done_callback)

        return ResearchResponse(
            query=request.query,
            task_id=task_id,
            status="in_progress",
            answer=None,
            results=[],
            provider="searxng",
        )

    async def _run_research(
        self, task_id: str, request: ResearchRequest, llm: Optional[Any]
    ) -> None:
        """Background task: perform multi-step research and store results."""
        try:
            # Step 1: Multiple search angles
            angles = [
                request.query,
                f"{request.query} overview",
                f"{request.query} latest developments",
                f"{request.query} analysis",
            ]
            all_results: List[Dict[str, Any]] = []
            for angle in angles[:3]:
                try:
                    results = await self._call_adapter(
                        "unified_search",
                        angle,
                        max_results=request.max_results or 5,
                        language=request.language,
                    )
                    all_results.extend(results)
                except Exception:
                    continue

            # Deduplicate by URL
            seen: set[str] = set()
            unique_results: List[Dict[str, Any]] = []
            for r in all_results:
                url = r.get("url", "")
                if url and url not in seen:
                    seen.add(url)
                    unique_results.append(r)

            # Step 2: Fetch top results for more content
            top_results = unique_results[: request.max_results or 5]
            urls = [r.get("url", "") for r in top_results if r.get("url")]
            if urls:
                try:
                    extracted = await self._call_adapter(
                        "unified_extract",
                        urls,
                        include_raw_content=False,
                    )
                    # Merge extracted content back into results
                    content_map = {e.get("url"): e.get("content", "") for e in extracted}
                    for r in top_results:
                        url = r.get("url", "")
                        if url in content_map and content_map[url]:
                            r["content"] = content_map[url]
                except Exception:
                    pass

            # Step 3: LLM synthesis
            answer = ""
            if llm is not None and top_results:
                context_parts: List[str] = []
                for r in top_results[:5]:
                    title = r.get("title", "")
                    content = r.get("content", "")
                    url = r.get("url", "")
                    if content:
                        context_parts.append(
                            f"Source: {title} ({url})\n{_clean_text(content, 1500)}\n"
                        )
                context = "\n".join(context_parts)[:6000]

                answer = await _llm_generate(
                    (
                        "You are a research assistant. Synthesize the following "
                        "search results into a comprehensive research report on "
                        f'"{request.query}". Include key findings, important '
                        "facts, and a conclusion. Cite sources by title and URL.\n\n"
                        f"{context}"
                    ),
                    max_tokens=1024,
                )
            elif top_results:
                # Fallback: concatenate top result contents
                parts = []
                for r in top_results[:3]:
                    if r.get("content"):
                        parts.append(r["content"])
                answer = " ".join(parts)[:1000]

            result_items = [
                self.to_result_item(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    provider="searxng",
                )
                for r in top_results
            ]

            async with _research_tasks_lock:
                _research_tasks[task_id]["status"] = "completed"
                _research_tasks[task_id]["answer"] = answer
                _research_tasks[task_id]["results"] = result_items

        except Exception as exc:  # pylint: disable=broad-except
            async with _research_tasks_lock:
                _research_tasks[task_id]["status"] = "failed"
                _research_tasks[task_id]["answer"] = str(exc)

    # ------------------------------------------------------------------
    # Research Status (poll task status)
    # ------------------------------------------------------------------

    async def research_status(self, request: ResearchStatusRequest) -> ResearchStatusResponse:
        """Poll the status of a research task created by ``research``."""
        await _cleanup_research_tasks()

        async with _research_tasks_lock:
            task = _research_tasks.get(request.task_id)

        if task is None:
            return ResearchStatusResponse(
                task_id=request.task_id,
                status="not_found",
                answer=None,
                results=[],
                provider="searxng",
            )

        return ResearchStatusResponse(
            task_id=request.task_id,
            status=task["status"],
            answer=task.get("answer"),
            results=task.get("results", []),
            provider="searxng",
        )

    @staticmethod
    def _research_done_callback(task: asyncio.Task):
        """Log unhandled exceptions from the background research task."""
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc is not None:
            import sys
            print(f"[searx] research task failed: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------
    # Highlights (LLM-assisted: generate highlights/context)
    # ------------------------------------------------------------------

    async def highlights(self, request: HighlightsRequest) -> HighlightsResponse:
        """Generate LLM-assisted highlights / LLM context.

        Searches for content matching ``query`` (or fetches ``urls``),
        then uses the inference LLM to produce rich, citation-ready highlights
        and combined context text.
        """
        llm = get_inference_provider()

        results: List[Dict[str, Any]] = []
        context_parts: List[str] = []

        if request.urls:
            # Fetch content from provided URLs
            extracted = await self._call_adapter(
                "unified_extract",
                request.urls,
                include_raw_content=request.include_raw_content,
            )
            for e in extracted:
                results.append(
                    self.to_result_item(
                        title=e.get("title") or e.get("url", ""),
                        url=e.get("url", ""),
                        content=e.get("content", ""),
                        provider="searxng",
                    )
                )
        elif request.query:
            # Search for content
            results = await self._call_adapter(
                "unified_search",
                request.query,
                max_results=request.max_results or 5,
                language=None,
            )

        # Generate LLM highlights
        context = ""
        if llm is not None and results:
            context_parts = []
            for r in results[: request.max_results or 5]:
                title = r.get("title", "")
                content = r.get("content", "")
                url = r.get("url", "")
                if content:
                    context_parts.append(
                        f"Source: {title}\nURL: {url}\n{_clean_text(content, 1000)}\n"
                    )
            context_input = "\n".join(context_parts)[:6000]

            try:
                context = await _llm_generate(
                    (
                        "Extract the key highlights and insights from the "
                        "following search results. Present them as bullet "
                        "points with source citations (title and URL). "
                        "Focus on the most important and actionable "
                        "information.\n\n"
                        f"{context_input}"
                    ),
                    max_tokens=512,
                )
            except Exception:
                context = ""
        elif results:
            # Fallback: concatenate top contents
            parts = []
            for r in results[:3]:
                if r.get("content"):
                    parts.append(r["content"])
            context = " ".join(parts)[:1000]

        return HighlightsResponse(
            query=request.query,
            results=results,
            context=context or None,
            provider="searxng",
        )

    # ------------------------------------------------------------------
    # Legal (LLM-assisted: legal document search and summarization)
    # ------------------------------------------------------------------

    async def legal(self, request: LegalRequest) -> LegalResponse:
        """Search for legal & public records and summarize with LLM.

        Performs SearXNG searches filtered toward legal domains, then uses
        the inference LLM to summarize findings into a legal-research style
        response with case citations and key holdings.
        """
        llm = get_inference_provider()

        # Augment query with legal terms
        legal_query = f"{request.query} law case statute regulation"
        results = await self._call_adapter(
            "unified_search",
            legal_query,
            max_results=request.max_results or 5,
        )

        result_items: List[Dict[str, Any]] = []
        summary = ""

        if llm is not None and results:
            context_parts: List[str] = []
            for r in results[:5]:
                title = r.get("title", "")
                content = r.get("content", "")
                url = r.get("url", "")
                if content:
                    context_parts.append(
                        f"Source: {title}\nURL: {url}\n{_clean_text(content, 1200)}\n"
                    )
            context_input = "\n".join(context_parts)[:6000]

            try:
                summary = await _llm_generate(
                    (
                        "You are a legal research assistant. Summarize the "
                        f"following search results related to '{request.query}'. "
                        "Provide: (1) key legal principles, (2) relevant case "
                        "or statute citations if mentioned, (3) a concise "
                        "conclusion. Do not provide legal advice; this is for "
                        "informational purposes only.\n\n"
                        f"{context_input}"
                    ),
                    max_tokens=1024,
                )
            except Exception:
                summary = ""

            for r in results[: request.max_results or 5]:
                result_items.append(
                    self.to_result_item(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        content=r.get("content", ""),
                        provider="searxng",
                    )
                )
        elif results:
            for r in results[: request.max_results or 5]:
                result_items.append(
                    self.to_result_item(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        content=r.get("content", ""),
                        provider="searxng",
                    )
                )
            parts = [r.get("content", "") for r in results[:3] if r.get("content")]
            summary = " ".join(parts)[:1000]

        return LegalResponse(
            query=request.query,
            results=result_items,
            provider="searxng",
        )
