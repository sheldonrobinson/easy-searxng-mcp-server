"""HTTP search adapter using aiohttp."""

import asyncio
import json
from typing import List, Optional, Tuple
from urllib.parse import urlencode, urlparse

import aiohttp
from bs4 import BeautifulSoup

from . import anubis
from .anubis import AnubisError
from .client import SearchError, SearchParameters, SearchQuery, SearchPort


class SearchResult:
    """Represents a single search result."""

    def __init__(self, title: str, url: str, content: str):
        self.title = title
        self.url = url
        self.content = content


class SearchResultCollection:
    """Collection of search results."""

    def __init__(self, results: List[SearchResult]):
        self.results = results


# Anubis anti-bot challenge page markers. "anubis_challenge" is the
# inline script id used by most deployments; within.website / xess are
# Anubis asset prefixes that also appear on newer versions which serve
# the challenge through JavaScript instead of an inline JSON script.
_ANUBIS_MARKERS = (
    "anubis_challenge",
    "anubis-challenge",
    "anubischallenge",
    "within.website",
    "making sure you",
    "xess.min.css",
    "make-challenge",
    "pass-challenge",
)

# "Quick check" interstitial served by some instances (e.g.
# search.jeremyh.xyz): a Google CAPTCHA relay where a human solves the
# challenge inside a remote-browser noVNC session (iframe pointing at
# /__google/vnc_lite.html). It cannot be solved programmatically.
_QUICK_CHECK_MARKERS = (
    "/__google/vnc_lite.html",
    "/__google/state",
    "/__google/pass?t=",
    "google needs a quick check",
    "<title>quick check</title>",
)

# Browser-like default headers. SearXNG instances with the built-in
# limiter enabled reject requests that lack typical browser headers:
# missing User-Agent / Accept-Language yield HTTP 429, and missing
# Sec-Fetch-* navigation headers make newer limiter builds silently
# redirect /search to the instance homepage instead of answering.
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:140.0) "
        "Gecko/20100101 Firefox/140.0"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.5",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}


def _detect_challenge(body: str) -> str:
    """Return the kind of anti-bot challenge found in a response body.

    Returns "anubis", "quick-check", or "" when no known challenge is
    present.
    """
    low = body.lower()
    if any(marker in low for marker in _ANUBIS_MARKERS):
        return "anubis"
    if any(marker in low for marker in _QUICK_CHECK_MARKERS):
        return "quick-check"
    return ""


class HttpSearchAdapter(SearchPort):
    """HTTP-based search adapter that delegates to a SearXNG instance."""

    def __init__(self, instance_url: str, timeout: int = 10, enable_bypass: bool = False):
        self.instance_url = instance_url.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._enable_bypass = enable_bypass

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                headers={
                    **_DEFAULT_HEADERS,
                    # Referer of a search typed into the instance's own
                    # search box on the homepage.
                    "Referer": f"{self.instance_url}/",
                },
            )
        return self._session

    def _search_url(
        self,
        query: SearchQuery,
        parameters: SearchParameters,
        json_output: bool,
    ) -> str:
        params = {
            "q": query.text,
            "categories": ",".join(parameters.categories),
            "engines": ",".join(parameters.engines),
            "language": parameters.language,
            "max_results": parameters.max_results,
            "safesearch": parameters.safe_search,
        }
        if parameters.time_range:
            params["time_range"] = parameters.time_range
        if json_output:
            params["format"] = "json"
        else:
            # The HTML parser supports SearXNG's simple theme.
            params["theme"] = "simple"
        return f"{self.instance_url}/search?{urlencode(params)}"

    @staticmethod
    async def _fetch(
        session: aiohttp.ClientSession, url: str
    ) -> Tuple[int, str, str]:
        async with session.get(url) as resp:
            content_type = resp.headers.get(
                "Content-Type", "unknown content type"
            )
            return resp.status, content_type, await resp.text()

    @staticmethod
    async def _fetch_with_cookie(
        session: aiohttp.ClientSession, url: str, cookie: str
    ) -> Tuple[int, str, str]:
        # Replay with the same User-Agent the challenge was solved with:
        # the Anubis auth cookie is minted for the solving session, so
        # matching UAs avoids any UA-consistency checks on replay.
        async with session.get(
            url, headers={"Cookie": cookie, "User-Agent": anubis._UA}
        ) as resp:
            content_type = resp.headers.get(
                "Content-Type", "unknown content type"
            )
            return resp.status, content_type, await resp.text()

    async def _solve_anubis_cookie(self, url: str) -> str:
        """Solve an Anubis proof-of-work challenge and return the cookie.

        The native backend for this platform (pwsolve on Windows,
        libanubis-solver on Linux/macOS) performs the PoW step; the rest of
        the flow is handled by the package's dependency-free inline solver.
        Both are synchronous, so the work runs in an executor.

        Raises:
            anubis.AnubisError: When the challenge cannot be solved, with
                ``stage`` indicating where the failure occurred.
        """
        loop = asyncio.get_running_loop()
        cookie = await loop.run_in_executor(
            None,
            anubis.primary_solve_cookie,
            # Solve against the URL that actually returned the
            # challenge. The site origin often serves no challenge at
            # all (e.g. baresearch.org's root is a plain SearXNG
            # homepage), which made every solve fail at challenge
            # detection. Anubis also binds the auth cookie to the
            # redir path, so the exact failing URL must be solved.
            url,
        )
        return cookie

    @staticmethod
    def _parse_html_results(
        body: str, max_results: int
    ) -> Optional[List[SearchResult]]:
        """Extract results from SearXNG's simple-theme HTML response."""
        soup = BeautifulSoup(body, "html.parser")
        if soup.find(id="results") is None:
            return None

        results = []
        for article in soup.select("#urls article.result"):
            title_link = article.select_one("h3 a[href]")
            if title_link is None:
                continue
            content_element = article.select_one("p.content")
            results.append(
                SearchResult(
                    title=title_link.get_text(" ", strip=True),
                    url=str(title_link.get("href", "")),
                    content=(
                        content_element.get_text(" ", strip=True)
                        if content_element is not None
                        else ""
                    ),
                )
            )
            if len(results) >= max_results:
                break
        return results

    def _anubis_error(
        self, exc: Optional[AnubisError] = None
    ) -> SearchError:
        detail = ""
        if exc is not None:
            stage = f" [{exc.stage}]" if exc.stage else ""
            detail = (
                f" The challenge solver failed at{stage}: {exc}"
            )
            if exc.cause is not None:
                detail += f" (caused by: {exc.cause})"
        return SearchError(
            f"SearXNG instance {self.instance_url} returned an "
            "Anubis anti-bot challenge instead of search results, and "
            "solving it failed or the challenge could not be cleared. "
            f"{detail} "
            "This instance blocks unattended API requests. Run with --embedded "
            "or set SEARXNG_URL to an instance that permits automated API "
            "access."
        )

    @staticmethod
    def _json_request_needs_html_fallback(
        status: int, content_type: str, body: str
    ) -> bool:
        """Whether a JSON-format response should be retried as HTML."""
        if status == 429:
            # Some limiter builds 429 the JSON API while HTML searches
            # keep working.
            return True
        if status == 403 and "403 forbidden" in body.lower():
            # JSON is not enabled in this instance's search.formats.
            return True
        if status == 200:
            media_type = content_type.split(";", 1)[0].strip().lower()
            if (
                media_type == "text/html"
                and 'id="results"' not in body
                and _detect_challenge(body) == ""
            ):
                # Newer limiter builds silently redirect /search to the
                # instance homepage instead of answering.
                return True
        return False

    @staticmethod
    def _looks_like_homepage(body: str) -> bool:
        """Whether body is the SearXNG homepage rather than a results page.

        The SearXNG limiter throttles bursts of automated requests by
        silently redirecting /search to the instance homepage (HTTP 302
        to '/', which HTTP clients follow to a 200 HTML page without any
        result markup). Distinguishing this from a JSON-disabled instance
        matters: a JSON-disabled instance still serves real results over
        HTML, so landing on the homepage for BOTH attempts means the
        client is being rate limited, not misconfigured.
        """
        lowered = body.lower()
        if 'name="endpoint" content="index"' in lowered:
            return True
        return "<title>redirecting...</title>" in lowered

    async def search(self, query: SearchQuery, parameters: SearchParameters):
        """Perform a search via HTTP to a SearXNG instance."""
        url = self._search_url(query, parameters, json_output=True)

        try:
            session = await self._get_session()
            status, content_type, body = await self._fetch(session, url)
        except aiohttp.ClientError as exc:
            raise SearchError(f"Search request failed: {exc}") from exc

        # Anubis challenge: solve it and retry the request with the cookie.
        anubis_exc: Optional[AnubisError] = None
        cookie: Optional[str] = None
        if _detect_challenge(body) == "anubis":
            if not self._enable_bypass:
                raise self._anubis_error(
                    AnubisError(
                        "Bypass is disabled. Pass --enable-bypass to attempt "
                        "automatic Anubis challenge solving.",
                        stage="bypass disabled",
                    )
                )
            try:
                cookie = await self._solve_anubis_cookie(url)
            except anubis.AnubisError as exc:
                anubis_exc = exc
                cookie = None
            if cookie:
                try:
                    status, content_type, body = await self._fetch_with_cookie(
                        session, url, cookie
                    )
                except aiohttp.ClientError as exc:
                    raise SearchError(f"Search request failed: {exc}") from exc
            if _detect_challenge(body) == "anubis":
                raise self._anubis_error(anubis_exc)

        # Most public instances do not serve the JSON API. Depending on
        # the SearXNG build, a JSON request is answered with a plain 403,
        # rate limited with 429 even though HTML searches keep working,
        # or silently redirected to the instance homepage (a 200 HTML
        # page without results markup). Retry each of those once as the
        # equivalent browser-style HTML search.
        if self._json_request_needs_html_fallback(status, content_type, body):
            html_url = self._search_url(
                query, parameters, json_output=False
            )
            try:
                if cookie:
                    status, content_type, body = (
                        await self._fetch_with_cookie(
                            session, html_url, cookie
                        )
                    )
                else:
                    status, content_type, body = await self._fetch(
                        session, html_url
                    )
            except aiohttp.ClientError as exc:
                raise SearchError(f"Search request failed: {exc}") from exc

        if _detect_challenge(body) == "quick-check":
            raise SearchError(
                f"SearXNG instance {self.instance_url} is protected by "
                "an interactive human challenge ('Quick check' Google "
                "CAPTCHA relay with a remote-browser noVNC session). It "
                "cannot be solved automatically, even with "
                "--enable-bypass. Use --embedded, or choose another "
                "instance from https://searx.space/ that permits "
                "automated access."
            )
        if _detect_challenge(body) == "anubis":
            if not self._enable_bypass:
                raise self._anubis_error(
                    AnubisError(
                        "Bypass is disabled. Pass --enable-bypass to attempt "
                        "automatic Anubis challenge solving.",
                        stage="bypass disabled",
                    )
                )
            raise self._anubis_error(anubis_exc)
        if status == 429:
            raise SearchError(
                f"SearXNG instance {self.instance_url} rate limited the "
                "request (HTTP 429). The request was not retried. Try again "
                "later, use --embedded, or configure another instance."
            )
        if status != 200:
            raise SearchError(
                f"Search request failed with status {status}: {body}"
            )

        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type == "application/json":
            try:
                data = json.loads(body)
            except json.JSONDecodeError as exc:
                raise SearchError(
                    f"SearXNG instance {self.instance_url} returned invalid "
                    "JSON."
                ) from exc
            results = []
            for item in data.get("results", [])[: parameters.max_results]:
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        content=item.get("content", ""),
                    )
                )
            return SearchResultCollection(results=results)

        if media_type == "text/html":
            results = self._parse_html_results(body, parameters.max_results)
            if results is not None:
                return SearchResultCollection(results=results)
            if self._looks_like_homepage(body):
                # Both the JSON request and the HTML fallback landed on
                # the instance homepage: the limiter is throttling this
                # client by silently redirecting /search to '/'.
                raise SearchError(
                    f"SearXNG instance {self.instance_url} redirected the "
                    "search to its homepage, which means its bot limiter "
                    "is throttling automated requests from this client "
                    "(the rate limiter redirects /search to '/' instead of "
                    "answering). Wait for the throttle window to pass, "
                    "reduce request volume, use --embedded, or configure "
                    "another instance from https://searx.space/."
                )

        raise SearchError(
            f"SearXNG instance {self.instance_url} returned {content_type} "
            "instead of JSON or recognizable SearXNG HTML results. Enable "
            "'json' under search.formats in the instance settings and ensure "
            "automated API access is allowed, or run with --embedded."
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
