"""Tests for SearXNG HTTP response handling."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from searxng_mcp import adapters  # noqa: E402
from searxng_mcp.adapters import HttpSearchAdapter  # noqa: E402
from searxng_mcp.client import (  # noqa: E402
    SearchError,
    SearchParameters,
    SearchQuery,
)


RESULT_HTML = """
<html><body>
  <div id="results">
    <div id="urls" role="main">
      <article class="result result-default category-general">
        <h3><a href="https://example.test/result">Example <em>result</em></a></h3>
        <p class="content">A <span>useful</span> description.</p>
      </article>
    </div>
  </div>
</body></html>
"""


class FakeResponse:
    def __init__(self, content_type, body="", status=200):
        self.status = status
        self.headers = {"Content-Type": content_type}
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def text(self):
        return self.body

    async def json(self):
        content_type = self.headers["Content-Type"]
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise aiohttp.ContentTypeError(
                request_info=SimpleNamespace(
                    real_url="https://baresearch.org/search"
                ),
                history=(),
                status=self.status,
                message=(
                    "Attempt to decode JSON with unexpected mimetype: "
                    f"{content_type}"
                ),
            )
        return json.loads(self.body)


class FakeSession:
    def __init__(self, *responses):
        self.responses = responses
        self.requested_urls = []
        self.requested_cookies = []

    def get(self, url, headers=None, **kwargs):
        self.requested_urls.append(url)
        self.requested_cookies.append((headers or {}).get("Cookie"))
        return self.responses[len(self.requested_urls) - 1]


class HttpSearchAdapterTests(IsolatedAsyncioTestCase):
    async def search_with(
        self, *responses, parameters=None, solve_cookie=None, enable_bypass=True
    ):
        adapter = HttpSearchAdapter(
            "https://baresearch.org/",
            enable_bypass=enable_bypass,
        )
        session = FakeSession(*responses)
        self.session = session
        with patch.object(
            adapter,
            "_get_session",
            new=AsyncMock(return_value=session),
        ), patch.object(
            adapter,
            "_solve_anubis_cookie",
            new=AsyncMock(return_value=solve_cookie),
        ):
            return await adapter.search(
                SearchQuery("test"),
                parameters or SearchParameters(max_results=5),
            )

    async def test_anubis_challenge_has_actionable_error(self):
        response = FakeResponse(
            "text/html; charset=utf-8",
            body=(
                "<title>Making sure you&#39;re not a bot!</title>"
                '<script id="anubis_challenge">{}</script>'
            ),
        )

        # No cookie could be solved (solve_cookie=None) -- the challenge
        # is surfaced as an actionable error.
        with self.assertRaises(SearchError) as raised:
            await self.search_with(response)

        message = str(raised.exception)
        self.assertIn("Anubis anti-bot challenge", message)
        self.assertIn("https://baresearch.org", message)
        self.assertIn("--embedded", message)
        self.assertEqual(len(self.session.requested_urls), 1)

    async def test_anubis_challenge_is_solved_and_retried(self):
        challenge = FakeResponse(
            "text/html; charset=utf-8",
            body=(
                "<title>Making sure you&#39;re not a bot!</title>"
                '<script id="anubis_challenge">{}</script>'
            ),
        )
        payload = {
            "results": [
                {
                    "title": "Result",
                    "url": "https://example.test/result",
                    "content": "Content",
                }
            ]
        }
        results = FakeResponse(
            "application/json; charset=utf-8",
            body=json.dumps(payload),
        )

        collection = await self.search_with(
            challenge,
            results,
            solve_cookie="nonce=abc; response=xyz",
        )

        # The challenge was solved and the search retried with the cookie.
        self.assertEqual(len(self.session.requested_urls), 2)
        self.assertIsNone(self.session.requested_cookies[0])
        self.assertEqual(
            self.session.requested_cookies[1], "nonce=abc; response=xyz"
        )
        self.assertEqual(len(collection.results), 1)
        self.assertEqual(collection.results[0].title, "Result")

    async def test_anubis_challenge_retried_but_unsolved_still_errors(self):
        # Challenge is solved (a cookie is returned) but the retry still
        # returns the challenge -- the error path remains.
        challenge = FakeResponse(
            "text/html; charset=utf-8",
            body=(
                "<title>Making sure you&#39;re not a bot!</title>"
                '<script id="anubis_challenge">{}</script>'
            ),
        )

        with self.assertRaises(SearchError) as raised:
            await self.search_with(
                challenge,
                challenge,
                solve_cookie="nonce=abc; response=xyz",
            )

        self.assertIn("Anubis anti-bot challenge", str(raised.exception))
        self.assertEqual(len(self.session.requested_urls), 2)

    async def test_anubis_challenge_bypass_disabled_raises_error(self):
        # When bypass is disabled, an Anubis challenge should raise an
        # error without attempting to solve it.
        adapter = HttpSearchAdapter(
            "https://baresearch.org/",
            enable_bypass=False,
        )
        session = FakeSession(
            FakeResponse(
                "text/html; charset=utf-8",
                body=(
                    "<title>Making sure you&#39;re not a bot!</title>"
                    '<script id="anubis_challenge">{}</script>'
                ),
            )
        )
        self.session = session
        with patch.object(
            adapter,
            "_get_session",
            new=AsyncMock(return_value=session),
        ):
            with self.assertRaises(SearchError) as raised:
                await adapter.search(
                    SearchQuery("test"),
                    SearchParameters(max_results=5),
                )

        message = str(raised.exception)
        self.assertIn("Anubis anti-bot challenge", message)
        self.assertIn("Bypass is disabled", message)
        self.assertIn("--enable-bypass", message)
        # Only one request should have been made (no retry with cookie)
        self.assertEqual(len(self.session.requested_urls), 1)

    async def test_quick_check_human_challenge_raises_clear_error(self):
        """The noVNC "Quick check" relay needs a human and is never solvable."""
        adapter = HttpSearchAdapter(
            "https://search.jeremyh.xyz/",
            enable_bypass=True,
        )
        session = FakeSession(
            FakeResponse(
                "text/html; charset=utf-8",
                body='<!doctype html>\n<html><head><meta charset="utf-8">\n<title>Quick check</title></head>\n<body>\n<div id="bar">Google needs a quick check. Google sees this site\'s connection, not yours.</div>\n<iframe id="f" scrolling="no"></iframe>\n<script>\nvar lite = "/__google/vnc_lite.html?path=__google/websockify";\nfetch("/__google/state" + (tok ? "" : "?fresh=1"), { cache: "no-store" })\n</script>\n</body></html>',
            )
        )
        self.session = session
        with patch.object(
            adapter,
            "_get_session",
            new=AsyncMock(return_value=session),
        ):
            with self.assertRaises(SearchError) as raised:
                await adapter.search(
                    SearchQuery("test"),
                    SearchParameters(max_results=5),
                )

        message = str(raised.exception)
        self.assertIn("Quick check", message)
        self.assertIn("cannot be solved automatically", message)
        self.assertIn("--embedded", message)
        # Even with bypass enabled, only one request is made.
        self.assertEqual(len(self.session.requested_urls), 1)

    async def test_anubis_detected_via_asset_markers_without_inline_script(self):
        """Newer Anubis pages may lack the inline anubis_challenge script."""
        adapter = HttpSearchAdapter(
            "https://baresearch.org/",
            enable_bypass=False,
        )
        session = FakeSession(
            FakeResponse(
                "text/html; charset=utf-8",
                body=(
                    "<title>Making sure you&#39;re not a bot!</title>"
                    '<link rel="stylesheet" '
                    'href="/.within.website/x/xess/xess.min.css">'
                ),
            )
        )
        self.session = session
        with patch.object(
            adapter,
            "_get_session",
            new=AsyncMock(return_value=session),
        ):
            with self.assertRaises(SearchError) as raised:
                await adapter.search(
                    SearchQuery("test"),
                    SearchParameters(max_results=5),
                )

        message = str(raised.exception)
        self.assertIn("Anubis anti-bot challenge", message)
        self.assertIn("--enable-bypass", message)

    def test_detect_challenge_kind(self):
        self.assertEqual(adapters._detect_challenge("<p>results</p>"), "")
        self.assertEqual(
            adapters._detect_challenge('<script id="anubis_challenge">{}'),
            "anubis",
        )
        self.assertEqual(
            adapters._detect_challenge("css at /.within.website/x"),
            "anubis",
        )
        self.assertEqual(
            adapters._detect_challenge("<title>Quick check</title>"),
            "quick-check",
        )

    async def test_unrecognized_html_explains_json_requirement(self):
        # A 200 HTML page without results markup now triggers the HTML
        # fallback first (limiter redirect-to-homepage case); when the
        # fallback also yields nothing usable, the actionable error fires.
        homepage = FakeResponse(
            "text/html; charset=utf-8",
            body="<html><body>Welcome to the instance</body></html>",
        )

        with self.assertRaises(SearchError) as raised:
            await self.search_with(homepage, homepage)

        message = str(raised.exception)
        self.assertIn("instead of JSON", message)
        self.assertIn("search.formats", message)
        self.assertIn("--embedded", message)

    async def test_limiter_homepage_redirect_reports_rate_limiting(self):
        # Landing on the instance homepage for BOTH the JSON request and
        # the HTML fallback is the limiter's silent-redirect throttle, so
        # the error must say rate limiting, not misconfigured JSON.
        homepage = FakeResponse(
            "text/html; charset=utf-8",
            body=(
                "<!DOCTYPE html><html><head>"
                '<meta name="endpoint" content="index">'
                "</head><body>SearXNG homepage</body></html>"
            ),
        )

        with self.assertRaises(SearchError) as raised:
            await self.search_with(homepage, homepage)

        message = str(raised.exception)
        self.assertIn("redirected the search to its homepage", message)
        self.assertIn("throttl", message)
        self.assertIn("rate limit", message.lower())

    async def test_results_page_is_not_mistaken_for_homepage(self):
        self.assertFalse(
            adapters.HttpSearchAdapter._looks_like_homepage(RESULT_HTML)
        )
        self.assertTrue(
            adapters.HttpSearchAdapter._looks_like_homepage(
                '<meta name="endpoint" content="index">'
            )
        )
        self.assertTrue(
            adapters.HttpSearchAdapter._looks_like_homepage(
                "<title>Redirecting...</title>"
            )
        )

    async def test_json_content_type_with_charset_is_accepted(self):
        payload = {
            "results": [
                {
                    "title": "Result",
                    "url": "https://example.test/result",
                    "content": "Content",
                }
            ]
        }
        response = FakeResponse(
            "application/json; charset=utf-8",
            body=json.dumps(payload),
        )

        collection = await self.search_with(
            response,
            parameters=SearchParameters(max_results=5, safe_search=0),
        )

        self.assertEqual(len(collection.results), 1)
        self.assertEqual(collection.results[0].title, "Result")
        query = parse_qs(urlsplit(self.session.requested_urls[0]).query)
        self.assertEqual(query["safesearch"], ["0"])

    async def test_searxng_html_results_are_supported(self):
        response = FakeResponse("text/html; charset=utf-8", body=RESULT_HTML)

        collection = await self.search_with(response)

        self.assertEqual(len(collection.results), 1)
        result = collection.results[0]
        self.assertEqual(result.title, "Example result")
        self.assertEqual(result.url, "https://example.test/result")
        self.assertEqual(result.content, "A useful description.")

    async def test_json_forbidden_retries_browser_style_html_search(self):
        forbidden = FakeResponse(
            "text/html; charset=utf-8",
            body="<title>403 Forbidden</title>",
            status=403,
        )
        results = FakeResponse("text/html; charset=utf-8", body=RESULT_HTML)

        collection = await self.search_with(forbidden, results)

        self.assertEqual(len(collection.results), 1)
        self.assertEqual(len(self.session.requested_urls), 2)
        json_query = parse_qs(urlsplit(self.session.requested_urls[0]).query)
        html_query = parse_qs(urlsplit(self.session.requested_urls[1]).query)
        self.assertEqual(json_query["format"], ["json"])
        self.assertNotIn("format", html_query)
        self.assertEqual(html_query["theme"], ["simple"])

    async def test_rate_limited_json_and_html_still_errors(self):
        # The JSON request is rate limited; the single HTML fallback is
        # attempted once and, when it is also rate limited, the 429 error
        # is surfaced without further retries.
        limited = FakeResponse(
            "text/html; charset=utf-8",
            body="Too Many Requests",
            status=429,
        )

        with self.assertRaises(SearchError) as raised:
            await self.search_with(limited, limited)

        self.assertIn("rate limit", str(raised.exception).lower())
        self.assertEqual(len(self.session.requested_urls), 2)

    async def test_rate_limited_json_falls_back_to_working_html(self):
        """Some limiter builds 429 the JSON API but serve HTML fine."""
        limited = FakeResponse(
            "text/html; charset=utf-8",
            body="Too Many Requests",
            status=429,
        )
        results = FakeResponse("text/html; charset=utf-8", body=RESULT_HTML)

        collection = await self.search_with(limited, results)

        self.assertEqual(len(collection.results), 1)
        self.assertEqual(len(self.session.requested_urls), 2)
        self.assertIn("format=json", self.session.requested_urls[0])
        self.assertNotIn("format=json", self.session.requested_urls[1])

    async def test_session_uses_browser_default_headers(self):
        """SearXNG limiter 429s/redirects requests lacking browser headers."""
        adapter = HttpSearchAdapter("https://baresearch.org/")
        session = await adapter._get_session()
        try:
            headers = session.headers
            self.assertIn("Firefox", headers.get("User-Agent", ""))
            self.assertEqual(headers.get("Accept-Language"), "en-US,en;q=0.5")
            self.assertIn("text/html", headers.get("Accept", ""))
            self.assertEqual(headers.get("Sec-Fetch-Dest"), "document")
            self.assertEqual(headers.get("Sec-Fetch-Mode"), "navigate")
            self.assertEqual(headers.get("Referer"), "https://baresearch.org/")
        finally:
            await adapter.close()

    async def test_json_silent_redirect_falls_back_to_html_search(self):
        """Limiter builds redirect /search?format=json to the homepage."""
        homepage = FakeResponse(
            "text/html; charset=utf-8",
            body="<html><body><h1>Welcome to the instance</h1></body></html>",
        )
        results = FakeResponse("text/html; charset=utf-8", body=RESULT_HTML)

        collection = await self.search_with(homepage, results)

        self.assertEqual(len(collection.results), 1)
        self.assertEqual(len(self.session.requested_urls), 2)
        self.assertIn("format=json", self.session.requested_urls[0])
        self.assertNotIn("format=json", self.session.requested_urls[1])
        self.assertIn("theme=simple", self.session.requested_urls[1])
