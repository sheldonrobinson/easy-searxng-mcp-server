"""Unified search/extract/answer API types.

Provides a generic request/response model that consolidates functionality
across Tavily, Brave Search, and Exa:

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

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class SearchProvider(str, Enum):
    TAVILY = "tavily"
    BRAVE = "brave"
    EXA = "exa"
    SEARXNG = "searxng"
    AUTO = "auto"


class SearchDepth(str, Enum):
    BASIC = "basic"
    ADVANCED = "advanced"


class SearchType(str, Enum):
    KEYWORD = "keyword"
    NEURAL = "neural"
    AUTO = "auto"


class TimeRange(str, Enum):
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    ALL = "all"


# ---------------------------------------------------------------------------
# Unified request models
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    """Unified search request.

    Consolidates Tavily.search, Brave.search, and Exa.search.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Search query string")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, brave, exa, searxng, or auto)"
    )
    max_results: Optional[int] = Field(
        5, ge=1, le=50, description="Maximum number of results to return"
    )
    time_range: Optional[TimeRange] = Field(
        None, description="Time range filter (day, week, month, year, all)"
    )
    language: Optional[str] = Field(
        None, description="Search language code (e.g. 'en', 'auto')"
    )
    country: Optional[str] = Field(
        None, description="Country code (e.g. 'US', 'DE')"
    )
    search_depth: Optional[SearchDepth] = Field(
        None, description="Tavily search depth (basic, advanced)"
    )
    search_type: Optional[SearchType] = Field(
        None, description="Exa search type (keyword, neural, auto)"
    )
    include_domains: Optional[List[str]] = Field(
        None, description="Restrict results to these domains"
    )
    exclude_domains: Optional[List[str]] = Field(
        None, description="Exclude these domains from results"
    )
    include_answer: Optional[bool] = Field(
        False, description="Include an AI-generated answer with results"
    )
    include_images: Optional[bool] = Field(
        False, description="Include image results"
    )
    include_raw_content: Optional[bool] = Field(
        False, description="Include full page content for each result"
    )
    exact_match: Optional[bool] = Field(
        False, description="Exact match query"
    )


class ExtractRequest(BaseModel):
    """Unified extract/contents request.

    Consolidates Tavily.extract and Exa.contents.
    """
    model_config = ConfigDict(extra="ignore")

    urls: List[str] = Field(
        ..., min_length=1, max_length=20, description="URLs to extract content from"
    )
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, exa, or auto)"
    )
    include_images: Optional[bool] = Field(
        False, description="Include images from the pages"
    )
    include_raw_content: Optional[bool] = Field(
        True, description="Include full page content"
    )


class AnswerRequest(BaseModel):
    """Unified answer request.

    Consolidates Brave.answers, Exa.answer, and Tavily.include_answer.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Question to answer")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, exa, tavily, or auto)"
    )
    max_results: Optional[int] = Field(
        5, ge=1, le=20, description="Maximum number of supporting sources"
    )
    language: Optional[str] = Field(None, description="Answer language")
    country: Optional[str] = Field(None, description="Country for localized answers")


class CrawlRequest(BaseModel):
    """Tavily crawl request."""
    model_config = ConfigDict(extra="ignore")

    url: str = Field(..., description="Starting URL to crawl")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, or auto)"
    )
    max_depth: Optional[int] = Field(
        2, ge=1, le=5, description="Maximum crawl depth"
    )
    max_breadth: Optional[int] = Field(
        10, ge=1, le=50, description="Maximum URLs per depth level"
    )
    include_images: Optional[bool] = Field(False, description="Include images")


class MapRequest(BaseModel):
    """Tavily map request."""
    model_config = ConfigDict(extra="ignore")

    url: str = Field(..., description="Website URL to map")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, or auto)"
    )
    max_depth: Optional[int] = Field(
        2, ge=1, le=5, description="Maximum mapping depth"
    )


class VideosRequest(BaseModel):
    """Brave video search request."""
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Video search query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, or auto)"
    )
    count: Optional[int] = Field(10, ge=1, le=50, description="Number of results")
    offset: Optional[int] = Field(0, ge=0, description="Result offset for pagination")
    country: Optional[str] = Field(None, description="Country code")
    search_lang: Optional[str] = Field(None, description="Search language")
    freshness: Optional[str] = Field(None, description="Freshness filter (pd, pw, pm, py)")


class ImagesRequest(BaseModel):
    """Brave image search request."""
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Image search query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, or auto)"
    )
    count: Optional[int] = Field(10, ge=1, le=50, description="Number of results")
    offset: Optional[int] = Field(0, ge=0, description="Result offset for pagination")
    country: Optional[str] = Field(None, description="Country code")
    search_lang: Optional[str] = Field(None, description="Search language")
    safesearch: Optional[str] = Field("moderate", description="Safe search (off, moderate, strict)")


class PlacesRequest(BaseModel):
    """Brave place search request."""
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Place search query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, or auto)"
    )
    latitude: Optional[float] = Field(None, description="Center latitude")
    longitude: Optional[float] = Field(None, description="Center longitude")
    location: Optional[str] = Field(None, description="Location name (e.g. 'San Francisco, CA')")
    radius: Optional[int] = Field(1000, ge=1, le=50000, description="Search radius in meters")
    count: Optional[int] = Field(10, ge=1, le=20, description="Number of results")
    categories: Optional[List[str]] = Field(None, description="Place categories")


class ResearchRequest(BaseModel):
    """Unified deep research request.

    Consolidates Tavily.research (POST /research) and Exa.deep-search
    (search with type=neural, useAutoprompt=true). Returns a task ID
    for polling when the provider supports async research.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Research query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, exa, or auto)"
    )
    max_results: Optional[int] = Field(5, ge=1, le=20, description="Max results per sub-query")
    search_depth: Optional[SearchDepth] = Field(SearchDepth.ADVANCED, description="Search depth (basic, advanced)")
    stream: Optional[bool] = Field(False, description="Stream research results as they arrive (Tavily only)")


class ResearchStatusRequest(BaseModel):
    """Tavily research task status request (GET /research/{task_id})."""
    model_config = ConfigDict(extra="ignore")

    task_id: str = Field(..., description="Research task ID returned by unified_research")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (tavily, or auto)"
    )


class HighlightsRequest(BaseModel):
    """Unified highlights / LLM context request.

    Consolidates Brave.llm-context (GET /llm/context) and Exa.highlights
    (search with highlights=true). Returns rich, citation-ready context
    for one or more URLs or a query.
    """
    model_config = ConfigDict(extra="ignore")

    query: Optional[str] = Field(
        None, description="Search query (Brave llm-context uses q; Exa highlights uses query)"
    )
    urls: Optional[List[str]] = Field(
        None, max_length=20, description="URLs to generate context for (Brave llm-context)"
    )
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, exa, or auto)"
    )
    max_results: Optional[int] = Field(
        5, ge=1, le=20, description="Maximum number of context snippets"
    )
    include_raw_content: Optional[bool] = Field(
        False, description="Include full page content for context"
    )


class NewsRequest(BaseModel):
    """Unified news search request.

    Consolidates Brave.news (GET /news/search) and Exa.news.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="News search query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (brave, exa, or auto)"
    )
    max_results: Optional[int] = Field(5, ge=1, le=50, description="Maximum number of results")
    time_range: Optional[TimeRange] = Field(
        None, description="Time range filter (day, week, month, year, all)"
    )
    language: Optional[str] = Field(None, description="News language code")
    country: Optional[str] = Field(None, description="Country code for localized news")


class LegalRequest(BaseModel):
    """Exa legal & public records search request."""
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Legal records search query")
    provider: Optional[SearchProvider] = Field(
        None, description="Provider to use (exa, or auto)"
    )
    max_results: Optional[int] = Field(5, ge=1, le=50, description="Maximum number of results")


# ---------------------------------------------------------------------------
# Unified response models
# ---------------------------------------------------------------------------

class SearchResultItem(BaseModel):
    """A single unified search result."""
    model_config = ConfigDict(extra="ignore")

    title: str = ""
    url: str = ""
    content: str = ""
    score: Optional[float] = None
    published_date: Optional[str] = None
    provider: Optional[str] = None
    image: Optional[str] = None


class SearchResponse(BaseModel):
    """Unified search response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    answer: Optional[str] = None
    results: List[SearchResultItem] = []
    images: List[str] = []
    provider: Optional[str] = None
    total_results: Optional[int] = None


class ExtractResultItem(BaseModel):
    """A single extracted page."""
    model_config = ConfigDict(extra="ignore")

    url: str
    title: Optional[str] = None
    content: str = ""
    images: List[str] = []
    provider: Optional[str] = None


class ExtractResponse(BaseModel):
    """Unified extract response."""
    model_config = ConfigDict(extra="ignore")

    results: List[ExtractResultItem] = []
    provider: Optional[str] = None


class AnswerResponse(BaseModel):
    """Unified answer response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    answer: str
    sources: List[SearchResultItem] = []
    provider: Optional[str] = None


class CrawlResponse(BaseModel):
    """Unified crawl response."""
    model_config = ConfigDict(extra="ignore")

    url: str
    results: List[ExtractResultItem] = []
    provider: Optional[str] = None


class MapResponse(BaseModel):
    """Unified map response."""
    model_config = ConfigDict(extra="ignore")

    url: str
    urls: List[str] = []
    provider: Optional[str] = None


class VideosResponse(BaseModel):
    """Unified video search response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


class ImagesResponse(BaseModel):
    """Unified image search response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


class PlacesResponse(BaseModel):
    """Unified place search response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


class ResearchResponse(BaseModel):
    """Unified deep research response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    task_id: str
    status: str = "pending"
    answer: Optional[str] = None
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


class ResearchStatusResponse(BaseModel):
    """Unified research task status response."""
    model_config = ConfigDict(extra="ignore")

    task_id: str
    status: str  # pending, in_progress, completed, failed
    answer: Optional[str] = None
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


class HighlightsResponse(BaseModel):
    """Unified highlights / LLM context response."""
    model_config = ConfigDict(extra="ignore")

    query: Optional[str] = None
    results: List[SearchResultItem] = []
    context: Optional[str] = None  # Combined LLM-ready context text
    provider: Optional[str] = None


class NewsResponse(BaseModel):
    """Unified news search response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    results: List[SearchResultItem] = []
    provider: Optional[str] = None
    total_results: Optional[int] = None


class LegalResponse(BaseModel):
    """Unified legal & public records response."""
    model_config = ConfigDict(extra="ignore")

    query: str
    results: List[SearchResultItem] = []
    provider: Optional[str] = None


# ---------------------------------------------------------------------------
# Error model
# ---------------------------------------------------------------------------

class SearchError(Exception):
    """Raised when a search operation fails."""

    def __init__(self, message: str, provider: Optional[str] = None):
        super().__init__(message)
        self.provider = provider
        self.message = message
