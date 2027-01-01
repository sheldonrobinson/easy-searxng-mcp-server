#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Konnek SearXNG MCP Server Agent.

Main entry point for the Konnek SearXNG MCP Server.
Provides search and web_search methods via MCP protocol.
Supports --embedded to start searxng in-process (no separate Flask server),
and --http / --searxng-url for connecting to a remote SearXNG instance.

Transports:
- stdio:  MCP over Standard Input/Output (default)
- streamable-http:  MCP over Streamable HTTP (Starlette + uvicorn)
"""

import argparse
import asyncio
import errno
import json
import logging
import os
import sys
import threading
import time as _time
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    Tool,
    TextContent,
)

from searxng_mcp import SearchError, SearchParameters, SearchPort, SearchQuery
from searxng_mcp import HttpSearchAdapter
from searxng_mcp.adapters import SearchResult, SearchResultCollection
from searxng_mcp.auto_select import select_instance, select_instances

from common.config import setup_logger
from unified_search import (
    router as unified_router,
    available_providers as unified_available_providers,
    SearchRequest,
    ExtractRequest,
    AnswerRequest,
    CrawlRequest,
    MapRequest,
    VideosRequest,
    ImagesRequest,
    PlacesRequest,
    ResearchRequest,
    ResearchStatusRequest,
    HighlightsRequest,
    NewsRequest,
    LegalRequest,
    SearchError as UnifiedSearchError,
)

from llm_search.adapter import (
    DEFAULT_EMBEDDINGS_DIM,
    DEFAULT_LOCAL_EMBEDDINGS_MODEL,
    SHERPA_ASR_MODEL_REPO,
    SHERPA_DIARIZE_EMBEDDING_FILE,
    SHERPA_DIARIZE_EMBEDDING_REPO,
    SHERPA_DIARIZE_SEGMENTATION_FILE,
    SHERPA_DIARIZE_SEGMENTATION_REPO,
    SearXAdapter,
    SearXAdapterConfig,
)


logger = setup_logger(level="INFO")

PACKAGE_NAME = "easy-searxng-mcp-server"


def _get_package_version() -> str:
    """Return the installed distribution version, if metadata is available."""
    try:
        return package_version(PACKAGE_NAME)
    except PackageNotFoundError:
        return "unknown"


# ---------------------------------------------------------------------------
# MCP Tool schema
# ---------------------------------------------------------------------------

WEB_SEARCH_TOOL = Tool(
    name="web_search",
    title="Konnek SearXNG Web Search",
    description=(
        "Use SearXNG to search the web for information. "
        "Returns relevant web content with customizable parameters."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query string",
                "minLength": 1,
            },
            "categories": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Search categories, e.g. ['general', 'images', 'news']"
                ),
            },
            "engines": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Search engines, e.g. ['google', 'bing', 'duckduckgo']"
                ),
            },
            "language": {
                "type": "string",
                "description": "Search language code (default: 'auto')",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results (default: 5)",
                "minimum": 1,
                "maximum": 50,
            },
            "time_range": {
                "type": "string",
                "description": "Time range filter",
                "enum": ["day", "week", "month", "year", "all"],
            },
            "safe_search": {
                "type": "integer",
                "description": (
                    "Safe-Search filter (0:normal, 1:moderate, 2:strict)"
                ),
                "minimum": 0,
                "maximum": 2,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)


# ---------------------------------------------------------------------------
# Unified search tool schemas (Tavily / Brave / Exa)
# ---------------------------------------------------------------------------

UNIFIED_SEARCH_TOOL = Tool(
    name="unified_search",
    title="Unified Web Search",
    description=(
        "Unified web search across Tavily, Brave Search, and Exa. "
        "Consolidates Tavily.search, Brave.search, and Exa.search. "
        "Set provider to force a specific backend; otherwise auto-selects "
        "from providers with configured API keys (TAVILY_API_KEY, "
        "BRAVE_API_KEY, EXA_API_KEY)."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query string",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "brave", "exa", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum number of results (default: 5)",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year", "all"],
                "description": "Time range filter",
            },
            "language": {
                "type": "string",
                "description": "Search language code (e.g. 'en')",
            },
            "country": {
                "type": "string",
                "description": "Country code (e.g. 'US', 'DE')",
            },
            "search_depth": {
                "type": "string",
                "enum": ["basic", "advanced"],
                "description": "Tavily search depth (default: basic)",
            },
            "search_type": {
                "type": "string",
                "enum": ["keyword", "neural", "auto"],
                "description": "Exa search type (default: auto)",
            },
            "include_domains": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Restrict results to these domains",
            },
            "exclude_domains": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Exclude these domains",
            },
            "include_answer": {
                "type": "boolean",
                "description": "Include an AI-generated answer (default: false)",
            },
            "include_images": {
                "type": "boolean",
                "description": "Include image results (default: false)",
            },
            "include_raw_content": {
                "type": "boolean",
                "description": "Include full page content (default: false)",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_EXTRACT_TOOL = Tool(
    name="unified_extract",
    title="Unified Page Extraction",
    description=(
        "Unified page content extraction across Tavily and Exa. "
        "Consolidates Tavily.extract and Exa.contents. "
        "Fetches and returns the main content of one or more URLs."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "URLs to extract content from (1-20)",
                "minItems": 1,
                "maxItems": 20,
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "exa", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "include_images": {
                "type": "boolean",
                "description": "Include images from pages (default: false)",
            },
            "include_raw_content": {
                "type": "boolean",
                "description": "Include full page content (default: true)",
            },
        },
        "required": ["urls"],
        "additionalProperties": False,
    },
)

UNIFIED_ANSWER_TOOL = Tool(
    name="unified_answer",
    title="Unified Question Answering",
    description=(
        "Unified question answering with citations across Brave, Exa, and Tavily. "
        "Consolidates Brave.answers, Exa.answer, and Tavily.include_answer. "
        "Returns an AI-generated answer with supporting source citations."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Question to answer",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "exa", "tavily", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of supporting sources (default: 5)",
            },
            "language": {
                "type": "string",
                "description": "Answer language code",
            },
            "country": {
                "type": "string",
                "description": "Country code for localized answers",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_CRAWL_TOOL = Tool(
    name="unified_crawl",
    title="Unified Web Crawl",
    description=(
        "Recursively crawl a website starting from a URL (Tavily only). "
        "Consolidates Tavily.crawl."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Starting URL to crawl",
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_depth": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "Maximum crawl depth (default: 2)",
            },
            "max_breadth": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum URLs per depth level (default: 10)",
            },
            "include_images": {
                "type": "boolean",
                "description": "Include images (default: false)",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    },
)

UNIFIED_MAP_TOOL = Tool(
    name="unified_map",
    title="Unified Site Map",
    description=(
        "Map a website's URL structure (Tavily only). "
        "Consolidates Tavily.map."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Website URL to map",
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_depth": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "Maximum mapping depth (default: 2)",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    },
)

UNIFIED_VIDEOS_TOOL = Tool(
    name="unified_videos",
    title="Unified Video Search",
    description=(
        "Unified video search (Brave only). "
        "Consolidates Brave.videos."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Video search query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "count": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Number of results (default: 10)",
            },
            "offset": {
                "type": "integer",
                "minimum": 0,
                "description": "Result offset for pagination (default: 0)",
            },
            "country": {
                "type": "string",
                "description": "Country code",
            },
            "search_lang": {
                "type": "string",
                "description": "Search language code",
            },
            "freshness": {
                "type": "string",
                "description": "Freshness filter (pd, pw, pm, py)",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_IMAGES_TOOL = Tool(
    name="unified_images",
    title="Unified Image Search",
    description=(
        "Unified image search (Brave only). "
        "Consolidates Brave.images."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Image search query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "count": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Number of results (default: 10)",
            },
            "offset": {
                "type": "integer",
                "minimum": 0,
                "description": "Result offset for pagination (default: 0)",
            },
            "country": {
                "type": "string",
                "description": "Country code",
            },
            "search_lang": {
                "type": "string",
                "description": "Search language code",
            },
            "safesearch": {
                "type": "string",
                "enum": ["off", "moderate", "strict"],
                "description": "Safe search level (default: moderate)",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_PLACES_TOOL = Tool(
    name="unified_places",
    title="Unified Place Search",
    description=(
        "Unified place/local search (Brave only). "
        "Consolidates Brave.places."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Place search query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "latitude": {
                "type": "number",
                "description": "Center latitude",
            },
            "longitude": {
                "type": "number",
                "description": "Center longitude",
            },
            "location": {
                "type": "string",
                "description": "Location name (e.g. 'San Francisco, CA')",
            },
            "radius": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50000,
                "description": "Search radius in meters (default: 1000)",
            },
            "count": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Number of results (default: 10)",
            },
            "categories": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Place categories",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_RESEARCH_TOOL = Tool(
    name="unified_research",
    title="Unified Research Task",
    description=(
        "Create an asynchronous multi-step research task (Tavily only). "
        "Consolidates Tavily.research. Returns a task ID for polling."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Research query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Max results per sub-query (default: 5)",
            },
            "search_depth": {
                "type": "string",
                "enum": ["basic", "advanced"],
                "description": "Search depth (default: advanced)",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)


UNIFIED_RESEARCH_STATUS_TOOL = Tool(
    name="unified_research_status",
    title="Unified Research Task Status",
    description=(
        "Poll the status of an asynchronous research task (Tavily only). "
        "Consolidates Tavily research task status (GET /research/{task_id}). "
        "Returns the task status, answer, and results when completed."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Research task ID returned by unified_research",
            },
            "provider": {
                "type": "string",
                "enum": ["tavily", "auto"],
                "description": "Provider to use (default: auto)",
            },
        },
        "required": ["task_id"],
        "additionalProperties": False,
    },
)

UNIFIED_HIGHLIGHTS_TOOL = Tool(
    name="unified_highlights",
    title="Unified Highlights / LLM Context",
    description=(
        "Unified highlights / LLM context across Brave and Exa. "
        "Consolidates Brave.llm-context (GET /llm/context) and Exa.highlights. "
        "Returns rich, citation-ready context for a query or URLs."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query for context generation",
            },
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "URLs to generate context for (Brave llm-context)",
                "maxItems": 20,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "exa", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of context snippets (default: 5)",
            },
            "include_raw_content": {
                "type": "boolean",
                "description": "Include full page content for context (default: false)",
            },
        },
        "required": [],
        "additionalProperties": False,
    },
)

UNIFIED_NEWS_TOOL = Tool(
    name="unified_news",
    title="Unified News Search",
    description=(
        "Unified news search across Brave and Exa. "
        "Consolidates Brave.news (GET /news/search) and Exa.news."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "News search query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["brave", "exa", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum number of results (default: 5)",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year", "all"],
                "description": "Time range filter",
            },
            "language": {
                "type": "string",
                "description": "News language code",
            },
            "country": {
                "type": "string",
                "description": "Country code for localized news",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

UNIFIED_LEGAL_TOOL = Tool(
    name="unified_legal",
    title="Unified Legal & Public Records Search",
    description=(
        "Unified legal & public records search (Exa only). "
        "Consolidates Exa legal & public records."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Legal records search query",
                "minLength": 1,
            },
            "provider": {
                "type": "string",
                "enum": ["exa", "auto"],
                "description": "Provider to use (default: auto)",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum number of results (default: 5)",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)





# ---------------------------------------------------------------------------
# Search port wrapper
# ---------------------------------------------------------------------------

class KonnekSearchPort(SearchPort):
    """SearchPort that delegates to an HttpSearchAdapter.

    Embedded mode can provide the instance URL after MCP initialization so
    slow SearXNG imports do not block the stdio handshake.
    """

    def __init__(self, instance_url: Optional[str] = None, enable_bypass: bool = False):
        self._adapter: Optional[HttpSearchAdapter] = None
        self._startup_error: Optional[Exception] = None
        self._ready = threading.Event()
        self._enable_bypass = enable_bypass
        if instance_url is not None:
            self.set_instance_url(instance_url)

    def set_instance_url(self, instance_url: str) -> None:
        """Mark the backend ready and route searches to its bound URL."""
        self._adapter = HttpSearchAdapter(
            instance_url=instance_url,
            timeout=30,
            enable_bypass=self._enable_bypass,
        )
        self._ready.set()

    def set_startup_error(self, error: Exception) -> None:
        """Release waiting searches with an actionable startup failure."""
        self._startup_error = error
        self._ready.set()

    async def _get_adapter(self) -> HttpSearchAdapter:
        while not self._ready.is_set():
            await asyncio.sleep(0.05)
        if self._startup_error is not None:
            raise SearchError(
                f"SearXNG startup failed: {self._startup_error}"
            ) from self._startup_error
        if self._adapter is None:  # Defensive: ready requires a URL or error.
            raise SearchError("SearXNG backend is not configured")
        return self._adapter

    async def search(
        self, query: SearchQuery, parameters: SearchParameters
    ):
        adapter = await self._get_adapter()
        result = await adapter.search(query, parameters)
        config = SearXAdapter.get_searx_config()
        if (
            not result.results
            or config is None
            or not (config.smart or config.embeddings_url)
        ):
            return result

        raw_results = [
            {
                "title": item.title,
                "url": item.url,
                "content": item.content,
            }
            for item in result.results
        ]
        reranked = await SearXAdapter.crawl(
            search_results=raw_results,
            query=query.text,
            max_results=parameters.max_results,
            timeout=config.timeout or 10,
            user_agent=config.user_agent or "Mozilla/5.0",
            embeddings_url=config.embeddings_url,
            embeddings_model=config.embeddings_model,
            embeddings_dim=(
                config.embeddings_dim
                if config.embeddings_dim is not None
                else DEFAULT_EMBEDDINGS_DIM
            ),
            rerank_top_k=config.rerank_top_k or 5,
            smart=config.smart,
            embeddings_pooling=config.embeddings_pooling,
        )
        return SearchResultCollection(
            results=[
                SearchResult(
                    title=item.title or "",
                    url=item.url or "",
                    content=item.content or "",
                )
                for item in reranked.results
            ]
        )

    async def close(self):
        if self._adapter is not None:
            await self._adapter.close()


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

class KonnekMCPServer:
    """MCP server wrapping Konnek SearXNG search functionality."""

    def __init__(self, search_port: SearchPort):
        self._search_port = search_port
        self._server = Server("easy-searxng-mcp-server")
        self._register_handlers()
    @property
    def server(self) -> Server:
        """Return the underlying MCP Server instance."""
        return self._server

    def _register_handlers(self) -> None:
        """Register MCP protocol handlers."""

        async def handle_list_tools(
            ctx, request: PaginatedRequestParams,
        ) -> ListToolsResult:
            """List available MCP tools."""
            return ListToolsResult(
                tools=[
                    WEB_SEARCH_TOOL,
                    UNIFIED_SEARCH_TOOL,
                    UNIFIED_EXTRACT_TOOL,
                    UNIFIED_ANSWER_TOOL,
                    UNIFIED_CRAWL_TOOL,
                    UNIFIED_MAP_TOOL,
                    UNIFIED_VIDEOS_TOOL,
                    UNIFIED_IMAGES_TOOL,
                    UNIFIED_PLACES_TOOL,
                    UNIFIED_RESEARCH_TOOL,
                    UNIFIED_RESEARCH_STATUS_TOOL,
                    UNIFIED_HIGHLIGHTS_TOOL,
                    UNIFIED_NEWS_TOOL,
                    UNIFIED_LEGAL_TOOL,
                ]
            )

        self._server.add_request_handler(
            "tools/list", PaginatedRequestParams, handle_list_tools
        )

        async def handle_call_tool(
            ctx, request: CallToolRequestParams,
        ) -> CallToolResult:
            """Handle MCP tool calls."""
            if request.name not in (
                WEB_SEARCH_TOOL.name,
                UNIFIED_SEARCH_TOOL.name,
                UNIFIED_EXTRACT_TOOL.name,
                UNIFIED_ANSWER_TOOL.name,
                UNIFIED_CRAWL_TOOL.name,
                UNIFIED_MAP_TOOL.name,
                UNIFIED_VIDEOS_TOOL.name,
                UNIFIED_IMAGES_TOOL.name,
                UNIFIED_PLACES_TOOL.name,
                UNIFIED_RESEARCH_TOOL.name,
                UNIFIED_RESEARCH_STATUS_TOOL.name,
                UNIFIED_HIGHLIGHTS_TOOL.name,
                UNIFIED_NEWS_TOOL.name,
                UNIFIED_LEGAL_TOOL.name,
            ):
                raise ValueError(f"Unsupported tool: {request.name}")

            # Route unified search/extract/answer/crawl/map/videos/images/places/research
            # tools to the unified provider router (Tavily / Brave / Exa).
            unified_tool_names = {
                UNIFIED_SEARCH_TOOL.name,
                UNIFIED_EXTRACT_TOOL.name,
                UNIFIED_ANSWER_TOOL.name,
                UNIFIED_CRAWL_TOOL.name,
                UNIFIED_MAP_TOOL.name,
                UNIFIED_VIDEOS_TOOL.name,
                UNIFIED_IMAGES_TOOL.name,
                UNIFIED_PLACES_TOOL.name,
                UNIFIED_RESEARCH_TOOL.name,
                UNIFIED_RESEARCH_STATUS_TOOL.name,
                UNIFIED_HIGHLIGHTS_TOOL.name,
                UNIFIED_NEWS_TOOL.name,
                UNIFIED_LEGAL_TOOL.name,
            }
            if request.name in unified_tool_names:
                return await _handle_unified_tool(request.name, arguments)

            arguments = request.arguments or {}
            query = arguments.get("query")

            if not query or not isinstance(query, str) or not query.strip():
                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text="Error: Missing required parameter: query",
                        )
                    ],
                    isError=True,
                )

            try:
                # Build search parameters
                categories = arguments.get("categories")
                engines = arguments.get("engines")
                language = arguments.get("language", "auto")
                max_results = arguments.get("max_results", 5)
                time_range = arguments.get("time_range", "all")
                safe_search = arguments.get("safe_search", 1)

                valid_time_ranges = {"day", "week", "month", "year"}
                tr = time_range if time_range in valid_time_ranges else None

                params = SearchParameters(
                    categories=tuple(categories) if categories else ("general",),
                    engines=tuple(engines)
                    if engines
                    else ("google", "bing", "duckduckgo"),
                    language=language,
                    max_results=max_results,
                    time_range=tr,
                    safe_search=safe_search,
                )

                result = await self._search_port.search(
                    SearchQuery(text=query), parameters=params
                )

                if not result or not result.results:
                    return CallToolResult(
                        content=[
                            TextContent(
                                type="text",
                                text=f"No results found for {query!r}.",
                            )
                        ]
                    )

                # Format results as text
                formatted = []
                for i, r in enumerate(result.results):
                    formatted.append(
                        f"[{i + 1}] {r.title}\n"
                        f"URL: {r.url}\n"
                        f"{r.content}\n"
                    )

                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text="\n".join(formatted),
                        )
                    ]
                )



            except SearchError as exc:
                logger.error("Search execution failed: %s", exc)
                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text=f"Search failed: {str(exc)}",
                        )
                    ],
                    isError=True,
                )


            except Exception as exc:  # pylint: disable=broad-except
                logger.error("Tool execution error: %s", exc, exc_info=True)
                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text=f"Search failed: {str(exc)}",
                        )
                    ],
                    isError=True,
                )

        self._server.add_request_handler(
            "tools/call", CallToolRequestParams, handle_call_tool
        )



# ---------------------------------------------------------------------------
# Unified search tool dispatch
# ---------------------------------------------------------------------------

async def _handle_unified_tool(
    name: str, arguments: Dict[str, Any],
) -> CallToolResult:
    """Dispatch a unified search tool call to the appropriate provider."""
    try:
        if name == UNIFIED_SEARCH_TOOL.name:
            req = SearchRequest(**arguments)
            resp = await unified_router.search(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_EXTRACT_TOOL.name:
            req = ExtractRequest(**arguments)
            resp = await unified_router.extract(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_ANSWER_TOOL.name:
            req = AnswerRequest(**arguments)
            resp = await unified_router.answer(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_CRAWL_TOOL.name:
            req = CrawlRequest(**arguments)
            resp = await unified_router.crawl(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_MAP_TOOL.name:
            req = MapRequest(**arguments)
            resp = await unified_router.map(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_VIDEOS_TOOL.name:
            req = VideosRequest(**arguments)
            resp = await unified_router.videos(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_IMAGES_TOOL.name:
            req = ImagesRequest(**arguments)
            resp = await unified_router.images(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_PLACES_TOOL.name:
            req = PlacesRequest(**arguments)
            resp = await unified_router.places(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_RESEARCH_TOOL.name:
            req = ResearchRequest(**arguments)
            resp = await unified_router.research(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_RESEARCH_STATUS_TOOL.name:
            req = ResearchStatusRequest(**arguments)
            resp = await unified_router.research_status(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_HIGHLIGHTS_TOOL.name:
            req = HighlightsRequest(**arguments)
            resp = await unified_router.highlights(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_NEWS_TOOL.name:
            req = NewsRequest(**arguments)
            resp = await unified_router.news(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        if name == UNIFIED_LEGAL_TOOL.name:
            req = LegalRequest(**arguments)
            resp = await unified_router.legal(req)
            return CallToolResult(
                content=[TextContent(type="text", text=resp.model_dump_json(indent=2))]
            )

        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=f"Error: Unknown unified tool: {name}",
                )
            ],
            isError=True,
        )

    except UnifiedSearchError as exc:
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=f"Search error ({exc.provider or 'unknown'}): {exc.message}",
                )
            ],
            isError=True,
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Unified tool execution error: %s", exc, exc_info=True)
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=f"Unified search failed: {str(exc)}",
                )
            ],
            isError=True,
        )




# ---------------------------------------------------------------------------
# Embedded SearXNG
# ---------------------------------------------------------------------------


def _write_embedded_settings(
    host: str, port: int, settings_dir: Path
) -> Path:
    """Create an isolated SearXNG configuration with JSON search enabled."""
    import secrets

    import yaml

    template_path = (
        Path(__file__).resolve().parent
        / "runner"
        / "settings"
        / "settings_template.yml"
    )
    settings = yaml.safe_load(template_path.read_text(encoding="utf-8"))

    search_settings = settings.setdefault("search", {})
    formats = search_settings.setdefault("formats", ["html"])
    if "json" not in formats:
        formats.append("json")

    server_settings = settings.setdefault("server", {})
    server_settings.update(
        {
            "bind_address": host,
            "port": port,
            "secret_key": secrets.token_hex(32),
            "limiter": False,
            "method": "GET",
        }
    )

    settings_path = settings_dir / "settings.yml"
    settings_path.write_text(
        yaml.safe_dump(settings, sort_keys=False),
        encoding="utf-8",
    )
    return settings_path


def _start_embedded_searxng(host: str, port: int) -> str:
    """Start the real SearXNG WSGI app and return its bound URL."""
    import atexit
    import shutil
    import tempfile
    import urllib.request

    settings_dir = Path(tempfile.mkdtemp(prefix="easy-searxng-settings-"))
    atexit.register(shutil.rmtree, settings_dir, ignore_errors=True)
    settings_path = _write_embedded_settings(host, port, settings_dir)

    # searx.webapp reads its configuration during import.
    os.environ["SEARXNG_SETTINGS_PATH"] = str(settings_path)
    os.environ["SEARXNG_HOST"] = host
    os.environ["SEARXNG_PORT"] = str(port)

    from searx.webapp import app
    from werkzeug.serving import make_server

    httpd = make_server(host, port, app, threaded=True)
    bound_port = httpd.server_port
    server_thread = threading.Thread(
        target=httpd.serve_forever,
        name="embedded-searxng",
        daemon=True,
    )
    server_thread.start()

    def _stop_server():
        if server_thread.is_alive():
            httpd.shutdown()
            server_thread.join(timeout=5)
        httpd.server_close()

    atexit.register(_stop_server)

    url = f"http://{host}:{bound_port}"
    deadline = _time.monotonic() + 30
    last_error = None
    while _time.monotonic() < deadline:
        if not server_thread.is_alive():
            raise RuntimeError("Embedded SearXNG server stopped during startup")
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=1) as response:
                if response.status == 200:
                    logger.info("Embedded SearXNG server ready at %s", url)
                    return url
        except Exception as exc:  # pylint: disable=broad-except
            last_error = exc
        _time.sleep(0.1)

    raise RuntimeError(
        f"Embedded SearXNG server did not become ready at {url}"
    ) from last_error


def _start_embedded_searxng_async(
    host: str, port: int, search_port: KonnekSearchPort
) -> threading.Thread:
    """Start embedded SearXNG without delaying MCP transport startup."""

    def _start_backend():
        try:
            url = _start_embedded_searxng(host, port)
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Embedded SearXNG server failed to start")
            search_port.set_startup_error(exc)
        else:
            search_port.set_instance_url(url)

    thread = threading.Thread(
        target=_start_backend,
        name="embedded-searxng-startup",
        daemon=True,
    )
    thread.start()
    return thread


def _start_auto_select_async(
    search_port: KonnekSearchPort, enable_bypass: bool, top_n: int = 3
) -> threading.Thread:
    """Resolve ``--searxng-url auto`` without delaying MCP transport startup.

    Instance selection fetches the searx.space registry, geolocates and
    probes candidates, which can take tens of seconds. Blocking the stdio
    handshake on that work makes clients time out and kill the server, so
    selection runs in the background: the transport starts immediately and
    early searches wait on the deferred search port. A failed selection is
    surfaced as a SearchError on the first search instead of exiting
    before the MCP client has connected.

    ``top_n`` instances are resolved so the unified router can build a
    fallback / load-balancing pool; the single best instance is still bound
    to the single-instance search port.
    """

    def _resolve_auto():
        try:
            urls = select_instances(
                top_n=top_n, enable_bypass=enable_bypass)
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("SearXNG auto-selection failed: %s", exc)
            search_port.set_startup_error(exc)
        else:
            instance_url = urls[0] if urls else "https://searx.party"
            logger.info(
                "Auto-selected %d SearXNG instance(s): %s",
                len(urls), ", ".join(urls),
            )
            search_port.set_instance_url(instance_url)
            unified_router.configure_searxng_pool(urls, top_n)

    thread = threading.Thread(
        target=_resolve_auto,
        name="searxng-auto-select",
        daemon=True,
    )
    thread.start()
    return thread


def _is_stdio_pipe_error(exc: BaseException) -> bool:
    """Return True when exc is only the stdio pipe being closed.

    When an MCP client times out during the handshake, crashes, or is
    interrupted, it closes the server's stdout pipe mid-write. Windows
    reports flushing to that closed pipe as ``OSError: [Errno 22]
    Invalid argument`` (other platforms report EPIPE/EBADF), and anyio
    wraps the transport writer failure in an ExceptionGroup. Without
    handling, the server printed a full traceback after the client had
    already gone.
    """
    if isinstance(exc, OSError):
        return exc.errno in (errno.EINVAL, errno.EPIPE, errno.EBADF)
    # ExceptionGroup duck-typing (builtins on 3.11+, the exceptiongroup
    # backport on older interpreters) so anyio task-group failures are
    # inspected recursively.
    subexceptions = getattr(exc, "exceptions", None)
    if subexceptions is not None:
        return all(_is_stdio_pipe_error(e) for e in subexceptions)
    return False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


_MODEL_OPTION_ENV_VARS = {
    "asr_model_repo": "SHERPA_ASR_MODEL_REPO",
    "asr_model_dir": "SHERPA_ASR_MODEL_DIR",
    "asr_model_type": "SHERPA_ASR_MODEL_TYPE",
    "diar_segmentation_model": "SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL",
    "diar_segmentation_dir": "SHERPA_ASR_DIARIZE_SEGMENTATION_DIR",
    "diar_segmentation_repo": "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO",
    "diar_segmentation_file": "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE",
    "diar_embedding_model": "SHERPA_ASR_DIARIZE_EMBEDDING_MODEL",
    "diar_embedding_dir": "SHERPA_ASR_DIARIZE_EMBEDDING_DIR",
    "diar_embedding_repo": "SHERPA_ASR_DIARIZE_EMBEDDING_REPO",
    "diar_embedding_file": "SHERPA_ASR_DIARIZE_EMBEDDING_FILE",
    "inference_model_repo": "INFERENCE_MODEL_REPO",
    "inference_model_dir": "INFERENCE_MODEL_DIR",
    "inference_device": "INFERENCE_DEVICE",
    "inference_compute_type": "INFERENCE_COMPUTE_TYPE",
    "inference_provider": "INFERENCE_PROVIDER",
    "openai_inference_model": "OPENAI_INFERENCE_MODEL",
    "openai_base_url": "OPENAI_BASE_URL",
}


def _apply_model_options(args) -> None:
    """Export resolved model options into the environment.

    The transcriber reads its model configuration lazily from
    environment variables, so mapping the resolved options (CLI or
    profile) onto the same variables keeps a single resolution
    path. Unset options leave any environment value in place.
    """
    for arg_name, env_name in _MODEL_OPTION_ENV_VARS.items():
        value = getattr(args, arg_name, None)
        if value:
            os.environ[env_name] = str(value)
            logger.debug("Model option %s set: %s", env_name, value)


def main() -> None:
    """Main entry point for Konnek SearXNG MCP Server."""
    version = _get_package_version()
    parser = argparse.ArgumentParser(
        description=(
            "Konnek SearXNG MCP Server Agent "
            f"(package version: {version})"
        )
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version}",
        help="show package version and exit",
    )
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        choices=["stdio", "streamable-http"],
        help="MCP transport to use (default: stdio).",
    )
    parser.add_argument(
        "--embedded",
        action="store_true",
        help="Start the SearXNG web app in-process (background thread) on "
        "localhost, then connect via HttpSearchAdapter. No separate SearXNG "
        "server is required.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind for streamable-http transport (default: 8000).",
    )
    parser.add_argument(
        "--searxng-url",
        type=str,
        default=None,
        help="URL of the remote SearXNG instance "
        "(e.g., http://127.0.0.1:11888), or 'auto' to pick one "
        "automatically: a local instance on the default runner port "
        "(11888) first, then the best instance from https://searx.space/ "
        "matching this machine's region, quality grade, and latency "
        "(respects --enable-bypass).",
    )
    parser.add_argument(
        "--searxng-top-n",
        type=int,
        default=None,
        help="Maximum number of SearXNG instances in the fallback and "
        "load-balancing pool (default: 3, or the SEARXNG_TOP_N environment "
        "variable). Only applies when SEARXNG_URL lists multiple instances "
        "or in auto-select mode. Queries are round-robined across the pool "
        "and failed instances are skipped on HTTP 429 / bot-limiter / "
        "service-denial errors.",
    )
    parser.add_argument(
        "--sxng-port",
        type=int,
        default=0,
        help=(
            "Port for embedded SearXNG server. Use 0 for an available "
            "OS-assigned port (default: 0)."
        ),
    )
    parser.add_argument(
        "--sxng-host",
        type=str,
        default="127.0.0.1",
        help="Host for embedded SearXNG server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--enable-bypass",
        action="store_true",
        help=(
            "Enable automatic Anubis anti-bot challenge solving. When an "
            "Anubis-protected SearXNG instance is encountered, the server "
            "will attempt to solve the proof-of-work challenge and retry "
            "the request. Requires pwsolve (Windows) or libanubis-solver "
            "(Linux/macOS), with an inline Python fallback."
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["lite", "pro", "ultra"],
        help=(
            "Select a preset profile that configures embedding, ASR, "
            "diarization, and inference models together. Overrides individual "
            "model options and environment variables. Profiles: "
            "lite (fast, 384-dim MiniLM-L12, x-ASR zh-en, pyannote seg, "
            "Monad LLM), "
            "pro (balanced, 768-dim Granite multilingual, Parakeet ASR, "
            "reverb-diarization-v1, Qwen3.5-0.8B LLM), "
            "ultra (best quality, 1024-dim Arctic Embed, Whisper large-v3, "
            "reverb-diarization-v2, Qwen3.5-4B LLM). "
            "Default: lite (uses individual options/env vars to override)."
        ),
    )

    parser.add_argument(
        "--inference-model-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repo of the inference LLM model "
            "(default: jncraton/Monad-ct2-int8; env: INFERENCE_MODEL_REPO). "
            "Ignored when --profile is set unless explicitly provided. "
            "Applies when the local inference backend is active "
            "(see --inference-provider)."
        ),
    )
    parser.add_argument(
        "--inference-model-dir",
        type=str,
        default=None,
        help=(
            "Local directory holding the inference model files; overrides "
            "the repo (env: INFERENCE_MODEL_DIR)."
        ),
    )
    parser.add_argument(
        "--inference-device",
        type=str,
        default=None,
        choices=["cpu", "cuda", "auto"],
        help=(
            "Device for inference model (default: auto; env: INFERENCE_DEVICE)."
        ),
    )
    parser.add_argument(
        "--inference-compute-type",
        type=str,
        default=None,
        choices=["int8", "int16", "float16", "float32", "auto"],
        help=(
            "Compute type for inference model (default: auto; "
            "env: INFERENCE_COMPUTE_TYPE)."
        ),
    )
    parser.add_argument(
        "--inference-provider",
        type=str,
        default=None,
        choices=["auto", "openai", "local"],
        help=(
            "Inference backend for LLM-assisted features (env: "
            "INFERENCE_PROVIDER). 'auto' (default) uses OpenAI Chat "
            "Completions when OPENAI_API_KEY is set and usable, otherwise "
            "the local CTranslate2 model; 'openai' forces OpenAI (model: "
            "OPENAI_INFERENCE_MODEL, default gpt-6-luna); 'local' forces "
            "the local model."
        ),
    )
    parser.add_argument(
        "--openai-inference-model",
        type=str,
        default=None,
        help=(
            "OpenAI model used by the OpenAI inference provider "
            "(env: OPENAI_INFERENCE_MODEL; default: gpt-6-luna). Also used "
            "for the one-time probe in 'auto' mode."
        ),
    )
    parser.add_argument(
        "--openai-base-url",
        type=str,
        default=None,
        help=(
            "Base URL for the OpenAI API (env: OPENAI_BASE_URL; default: "
            "https://api.openai.com/v1). Shared by the OpenAI inference "
            "provider and the 'openai' EMBEDDINGS_URL alias (which resolves "
            "to {base}/embeddings)."
        ),
    )

    parser.add_argument(
        "--smart",
        action="store_true",
        help=(
            "Enable VectorRAG reranking. Uses local CTranslate2 embeddings "
            "unless an OpenAI-compatible embeddings URL is configured."
        ),
    )
    parser.add_argument(
        "--embeddings-url",
        type=str,
        default=None,
        help=(
            "OpenAI-compatible embeddings endpoint URL, or 'openai' to use "
            "the shared OpenAI base URL ({OPENAI_BASE_URL}/embeddings; "
            "default: https://api.openai.com/v1/embeddings). Env var: "
            "EMBEDDINGS_URL; JINA_API_KEY, when set, is sent as the Bearer "
            "token instead of OPENAI_API_KEY (e.g. for the Jina endpoint "
            "https://api.jina.ai/v1/embeddings)."
        ),
    )
    parser.add_argument(
        "--embeddings-model",
        type=str,
        default=None,
        help=(
            "Remote model name or local pre-converted CTranslate2 Hugging "
            f"Face slug (local default: {DEFAULT_LOCAL_EMBEDDINGS_MODEL})."
        ),
    )
    parser.add_argument(
        "--embeddings-dim",
        type=int,
        default=None,
        help=f"Embedding dimension (default: {DEFAULT_EMBEDDINGS_DIM}).",
    )

    model_group = parser.add_argument_group(
        "speech model configuration",
        "Model selection for speech transcription and (opt-in) speaker "
        "diarization. Each option overrides the matching environment "
        "variable; unset options fall back to the environment and then "
        "to the built-in defaults.",
    )
    model_group.add_argument(
        "--asr-model-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repo of the speech transcription model "
            f"(default: {SHERPA_ASR_MODEL_REPO}; env: SHERPA_ASR_MODEL_REPO)."
        ),
    )
    model_group.add_argument(
        "--asr-model-dir",
        type=str,
        default=None,
        help=(
            "Local directory holding the transcription model files "
            "(encoder/decoder/joiner/tokens); overrides the repo "
            "(env: SHERPA_ASR_MODEL_DIR)."
        ),
    )
    model_group.add_argument(
        "--asr-model-type",
        type=str,
        default=None,
        choices=["transducer", "nemo_transducer", "cohere_transcribe", "whisper"],
        help=(
            "Model kind (backend) of the transcription model. "
            "Defaults to auto-detection from the configured repo: "
            "'nemo_transducer' for NeMo Parakeet TDT exports, "
            "'transducer' for X-ASR exports, 'cohere_transcribe' for "
            "Cohere Transcribe exports, 'whisper' for Whisper exports. "
            "Profiles select the matching "
            "kind automatically; set this only to override detection "
            "(env: SHERPA_ASR_MODEL_TYPE)."
        ),
    )
    model_group.add_argument(
        "--diar-segmentation-model",
        type=str,
        default=None,
        help=(
            "Local .onnx path of the speaker segmentation model; skips "
            "the download (env: SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL)."
        ),
    )
    model_group.add_argument(
        "--diar-segmentation-dir",
        type=str,
        default=None,
        help=(
            "Local directory holding the speaker segmentation model "
            "(env: SHERPA_ASR_DIARIZE_SEGMENTATION_DIR)."
        ),
    )
    model_group.add_argument(
        "--diar-segmentation-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repo of the speaker segmentation model "
            f"(default: {SHERPA_DIARIZE_SEGMENTATION_REPO}; "
            "env: SHERPA_ASR_DIARIZE_SEGMENTATION_REPO)."
        ),
    )
    model_group.add_argument(
        "--diar-segmentation-file",
        type=str,
        default=None,
        help=(
            "File to download from the segmentation repo "
            f"(default: {SHERPA_DIARIZE_SEGMENTATION_FILE}; "
            "env: SHERPA_ASR_DIARIZE_SEGMENTATION_FILE)."
        ),
    )
    model_group.add_argument(
        "--diar-embedding-model",
        type=str,
        default=None,
        help=(
            "Local .onnx path of the speaker embedding model; skips the "
            "download (env: SHERPA_ASR_DIARIZE_EMBEDDING_MODEL)."
        ),
    )
    model_group.add_argument(
        "--diar-embedding-dir",
        type=str,
        default=None,
        help=(
            "Local directory holding the speaker embedding model "
            "(env: SHERPA_ASR_DIARIZE_EMBEDDING_DIR)."
        ),
    )
    model_group.add_argument(
        "--diar-embedding-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repo of the speaker embedding model "
            f"(default: {SHERPA_DIARIZE_EMBEDDING_REPO}; "
            "env: SHERPA_ASR_DIARIZE_EMBEDDING_REPO)."
        ),
    )
    model_group.add_argument(
        "--diar-embedding-file",
        type=str,
        default=None,
        help=(
            "File to download from the embedding repo "
            f"(default: {SHERPA_DIARIZE_EMBEDDING_FILE}; "
            "env: SHERPA_ASR_DIARIZE_EMBEDDING_FILE)."
        ),
    )

    args = parser.parse_args()

    # Windows stdio: reconfigure stdout/stderr to UTF-8 so the MCP stdio
    # transport does not crash with OSError: [Errno 22] Invalid argument
    # on flush when writing non-ASCII or certain byte sequences to the
    # Windows console (default encoding is often cp1252).
    if sys.platform == "win32":
        for _stream in (sys.stdout, sys.stderr):
            if _stream is not None:
                try:
                    _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
                except (AttributeError, OSError, ValueError):
                    pass



    # --- Profile resolution ---
    # A --profile selection overrides individual model options and env vars
    # for the bundled models. Individual CLI options still take precedence
    # over the profile if explicitly provided.
    # Default profile is "lite" if not specified.
    # Profile embedding settings only apply when NO embeddings_url is configured
    # (i.e., for local models). Remote embeddings use their own model config.
    profile = args.profile
    if profile is None:
        profile = os.getenv("PROFILE", "lite")
    if profile is not None:
        profile = profile.strip().lower()
    if profile not in ("lite", "pro", "ultra"):
        parser.error(f"Invalid --profile value: {profile!r}. Choose from: lite, pro, ultra")

    # Define profile presets
    PROFILES = {
        "lite": {
            "embeddings_model": "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8",
            "embeddings_dim": 384,
            "asr_model_repo": "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03",
            "asr_model_type": "transducer",
            "diar_segmentation_repo": "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
            "diar_embedding_repo": "welcomyou/campplus-3dspeaker-200k-onnx",
            "inference_model_repo": "jncraton/Monad-ct2-int8",
            "inference_device": "auto",
            "inference_compute_type": "auto",
        },
        "pro": {
            "embeddings_model": "keisuke-miyako/granite-embedding-278m-multilingual-ct2-int8",
            "embeddings_dim": 768,
            "asr_model_repo": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8",
            "asr_model_type": "nemo_transducer",
            "diar_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v1",
            "diar_embedding_repo": "welcomyou/campplus-3dspeaker-200k-onnx",
            "inference_model_repo": "jncraton/Qwen3.5-0.8B-ct2-int8",
            "inference_device": "auto",
            "inference_compute_type": "auto",
        },
        "ultra": {
            "embeddings_model": "keisuke-miyako/snowflake-arctic-embed-m-v2.0-ct2-float16",
            "embeddings_dim": 1024,
            "asr_model_repo": "csukuangfj/sherpa-onnx-whisper-large-v3",
            "asr_model_type": "whisper",
            "diar_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v2",
            "diar_embedding_repo": "welcomyou/campplus-3dspeaker-200k-onnx",
            "inference_model_repo": "jncraton/Qwen3.5-4B-ct2-int8",
            "inference_device": "auto",
            "inference_compute_type": "auto",
        },
    }

    preset = PROFILES[profile]
    # Only apply profile defaults if the user didn't explicitly override via CLI
    # (argparse defaults to None, so we can check if the value is still None)
    # Profile embedding settings (embeddings_model, embeddings_dim) only apply
    # when NO embeddings_url is configured (local models only).
    embeddings_url_configured = bool(
        args.embeddings_url or os.getenv("EMBEDDINGS_URL")
    )
    for key, val in preset.items():
        if key in ("embeddings_model", "embeddings_dim") and embeddings_url_configured:
            continue  # Skip profile embedding settings for remote endpoints
        if getattr(args, key.replace('-', '_'), None) is None:
            setattr(args, key.replace('-', '_'), val)

    # Export the resolved speech/inference model options (CLI > profile >
    # environment) so the transcriber/TeapotLLM pick them up via env.
    _apply_model_options(args)

    # Determine embeddings configuration
    if args.embeddings_url:
        embeddings_url = args.embeddings_url
    elif os.getenv("EMBEDDINGS_URL"):
        embeddings_url = os.getenv("EMBEDDINGS_URL")
    else:
        embeddings_url = None

    if args.embeddings_model:
        embeddings_model = args.embeddings_model
    elif os.getenv("EMBEDDINGS_MODEL"):
        embeddings_model = os.getenv("EMBEDDINGS_MODEL")
    elif not embeddings_url:
        embeddings_model = DEFAULT_LOCAL_EMBEDDINGS_MODEL
    else:
        # Preserve support for remote servers with one preloaded model.
        embeddings_model = None

    if args.embeddings_dim is not None:
        embeddings_dim = args.embeddings_dim
    elif os.getenv("EMBEDDINGS_DIM"):
        embeddings_dim = int(os.getenv("EMBEDDINGS_DIM"))
    else:
        embeddings_dim = DEFAULT_EMBEDDINGS_DIM

    # Determine SearXNG URL. 'auto' is resolved in the background after the
    # MCP transport starts (see _start_auto_select_async) so the handshake
    # never waits on registry fetches and instance probing.
    searxng_url_auto = False
    # Maximum number of SearXNG instances in the fallback / load-balancing
    # pool. CLI option overrides the environment variable (default: 3).
    top_n = args.searxng_top_n
    if top_n is None:
        try:
            top_n = int(os.getenv("SEARXNG_TOP_N", "3"))
        except (TypeError, ValueError):
            top_n = 3
    top_n = max(1, top_n)

    if args.embedded:
        searxng_url = f"http://{args.sxng_host}:{args.sxng_port}"
    else:
        requested_url = (
            args.searxng_url
            or os.getenv("SEARXNG_URL")
            or ""
        )
        url_list = [u.strip() for u in requested_url.split(",") if u.strip()]
        if requested_url.strip().lower() == "auto":
            searxng_url_auto = True
            searxng_url = None  # Resolved by the background thread.
        elif url_list:
            pool = url_list[:top_n]
            unified_router.configure_searxng_pool(pool, top_n)
            searxng_url = pool[0]
        else:
            searxng_url = "https://searx.party"
            unified_router.configure_searxng_pool([searxng_url], top_n)

    # Configure SearX adapter (Tavily-compatible LLM search adapter)
    SearXAdapter.configure_searx_adapter(
        searx_config=SearXAdapterConfig(
            settings=None,
            smart=args.smart,
            embeddings_url=embeddings_url,
            embeddings_model=embeddings_model,
            embeddings_dim=embeddings_dim,
            embeddings_pooling=os.getenv("EMBEDDINGS_POOLING", "auto"),
        )
    )

    # Start embedded initialization in parallel with the MCP transport. Hosts
    # can enforce a short initialization deadline even when tool timeouts are
    # configured much higher. Early searches wait on the deferred search port.
    if args.embedded:
        logger.info("Starting embedded SearXNG server in-process...")
        search_port = KonnekSearchPort(
            enable_bypass=args.enable_bypass,
        )
        _start_embedded_searxng_async(
            args.sxng_host,
            args.sxng_port,
            search_port,
        )
    elif searxng_url_auto:
        logger.info(
            "Auto-selecting a SearXNG instance in the background; "
            "early searches wait for the selection to finish..."
        )
        search_port = KonnekSearchPort(
            enable_bypass=args.enable_bypass,
        )
        _start_auto_select_async(
            search_port,
            args.enable_bypass,
            top_n=top_n,
        )
    else:
        search_port = KonnekSearchPort(
            instance_url=searxng_url,
            enable_bypass=args.enable_bypass,
        )

    konnek_server = KonnekMCPServer(search_port=search_port)
    mcp_server = konnek_server.server

    # Run based on transport
    if args.transport == "stdio":
        logger.info("Starting MCP server on stdio transport...")

        async def _run_stdio():
            try:
                async with stdio_server() as (read_stream, write_stream):
                    await mcp_server.run(
                        read_stream,
                        write_stream,
                        mcp_server.create_initialization_options(),
                    )
            except Exception as exc:
                if _is_stdio_pipe_error(exc):
                    # The MCP client closed (or crashed) the stdio pipe,
                    # typically after a handshake timeout; Windows reports
                    # flushing to the closed pipe as OSError [Errno 22]
                    # Invalid argument. Shut down cleanly instead of
                    # crashing with a traceback the client will never read.
                    logger.error(
                        "stdio pipe closed by client; shutting down: %s", exc
                    )
                    return
                raise
            finally:
                await search_port.close()

        asyncio.run(_run_stdio())

    elif args.transport == "streamable-http":
        logger.info(
            "Starting MCP server on streamable-http transport at %s:%d ...",
            args.host, args.port,
        )

        app = mcp_server.streamable_http_app(
            streamable_http_path="/mcp",
            host=args.host,
        )

        config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_config=None,
        )
        server = uvicorn.Server(config)
        try:
            asyncio.run(server.serve())
        finally:
            asyncio.run(search_port.close())

    else:
        logger.error(
            "Unknown transport: %s. Use 'stdio' or 'streamable-http'.",
            args.transport,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
