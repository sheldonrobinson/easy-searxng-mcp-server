"""Unified search/extract/answer API package.

Provides a generic API that consolidates functionality across Tavily,
Brave Search, and Exa:

* ``search``      -> Tavily.search / Brave.search / Exa.search
* ``extract``     -> Tavily.extract / Exa.contents
* ``answer``      -> Brave.answers / Exa.answer / Tavily.include_answer
* ``crawl``       -> Tavily.crawl
* ``map``         -> Tavily.map
* ``videos``      -> Brave.videos
* ``images``      -> Brave.images
* ``places``      -> Brave.places
* ``research``    -> Tavily.research / Exa.deep-search (async deep research)
* ``highlights``  -> Brave.llm-context / Exa.highlights (rich context snippets)
* ``news``        -> Brave.news / Exa.news (news search)
* ``research_status`` -> Tavily research task status (GET /research/{task_id})
* ``legal``       -> Exa legal & public records
"""

from .router import router, ProviderRouter, available_providers
from .types import (
    SearchProvider,
    SearchRequest,
    SearchResponse,
    ExtractRequest,
    ExtractResponse,
    AnswerRequest,
    AnswerResponse,
    CrawlRequest,
    CrawlResponse,
    MapRequest,
    MapResponse,
    VideosRequest,
    VideosResponse,
    ImagesRequest,
    ImagesResponse,
    PlacesRequest,
    PlacesResponse,
    ResearchRequest,
    ResearchResponse,
    ResearchStatusRequest,
    ResearchStatusResponse,
    HighlightsRequest,
    HighlightsResponse,
    NewsRequest,
    NewsResponse,
    LegalRequest,
    LegalResponse,
    SearchError,
)

__all__ = [
    "router",
    "ProviderRouter",
    "available_providers",
    "SearchProvider",
    "SearchRequest",
    "SearchResponse",
    "ExtractRequest",
    "ExtractResponse",
    "AnswerRequest",
    "AnswerResponse",
    "CrawlRequest",
    "CrawlResponse",
    "MapRequest",
    "MapResponse",
    "VideosRequest",
    "VideosResponse",
    "ImagesRequest",
    "ImagesResponse",
    "PlacesRequest",
    "PlacesResponse",
    "ResearchRequest",
    "ResearchResponse",
    "ResearchStatusRequest",
    "ResearchStatusResponse",
    "HighlightsRequest",
    "HighlightsResponse",
    "NewsRequest",
    "NewsResponse",
    "LegalRequest",
    "LegalResponse",
    "SearchError",
]
