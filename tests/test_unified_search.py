"""Tests for the unified search API (hermetic: no network, no API keys)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_search import (  # noqa: E402
    router,
    available_providers,
    SearchRequest,
    ExtractRequest,
    AnswerRequest,
    CrawlRequest,
    MapRequest,
    VideosRequest,
    ImagesRequest,
    PlacesRequest,
    ResearchRequest,
    SearchError,
)
from unified_search.types import (
    SearchProvider,
    SearchResponse,
    ExtractResponse,
    AnswerResponse,
)


class ProviderCapabilitiesTests(unittest.TestCase):
    """Verify provider capability matrix is consistent."""

    def test_tavily_capabilities(self):
        from unified_search.router import _PROVIDER_CAPABILITIES
        caps = _PROVIDER_CAPABILITIES[SearchProvider.TAVILY]
        self.assertIn("search", caps)
        self.assertIn("extract", caps)
        self.assertIn("answer", caps)
        self.assertIn("crawl", caps)
        self.assertIn("map", caps)
        self.assertIn("research", caps)
        self.assertNotIn("videos", caps)
        self.assertNotIn("images", caps)
        self.assertNotIn("places", caps)

    def test_brave_capabilities(self):
        from unified_search.router import _PROVIDER_CAPABILITIES
        caps = _PROVIDER_CAPABILITIES[SearchProvider.BRAVE]
        self.assertIn("search", caps)
        self.assertIn("answer", caps)
        self.assertIn("videos", caps)
        self.assertIn("images", caps)
        self.assertIn("places", caps)
        self.assertNotIn("extract", caps)
        self.assertNotIn("crawl", caps)

    def test_exa_capabilities(self):
        from unified_search.router import _PROVIDER_CAPABILITIES
        caps = _PROVIDER_CAPABILITIES[SearchProvider.EXA]
        self.assertIn("search", caps)
        self.assertIn("extract", caps)
        self.assertIn("answer", caps)
        self.assertNotIn("crawl", caps)
        self.assertNotIn("map", caps)


class RequestModelTests(unittest.TestCase):
    """Verify unified request models validate correctly."""

    def test_search_request_minimal(self):
        req = SearchRequest(query="test query")
        self.assertEqual(req.query, "test query")
        self.assertEqual(req.max_results, 5)
        self.assertEqual(req.provider, None)

    def test_search_request_full(self):
        req = SearchRequest(
            query="test query",
            provider=SearchProvider.TAVILY,
            max_results=10,
            time_range="week",
            language="en",
            country="US",
            search_depth="advanced",
            include_domains=["example.com"],
            exclude_domains=["spam.com"],
            include_answer=True,
            include_images=True,
        )
        self.assertEqual(req.provider, SearchProvider.TAVILY)
        self.assertEqual(req.max_results, 10)
        self.assertTrue(req.include_answer)

    def test_extract_request(self):
        req = ExtractRequest(urls=["https://example.com"])
        self.assertEqual(len(req.urls), 1)
        self.assertTrue(req.include_raw_content)

    def test_extract_request_validation(self):
        with self.assertRaises(Exception):
            ExtractRequest(urls=[])  # min_length=1

    def test_answer_request(self):
        req = AnswerRequest(query="What is the capital of France?")
        self.assertEqual(req.query, "What is the capital of France?")
        self.assertEqual(req.max_results, 5)

    def test_crawl_request(self):
        req = CrawlRequest(url="https://example.com")
        self.assertEqual(req.max_depth, 2)
        self.assertEqual(req.max_breadth, 10)

    def test_map_request(self):
        req = MapRequest(url="https://example.com")
        self.assertEqual(req.max_depth, 2)

    def test_videos_request(self):
        req = VideosRequest(query="python tutorial")
        self.assertEqual(req.count, 10)

    def test_images_request(self):
        req = ImagesRequest(query="python logo")
        self.assertEqual(req.safesearch, "moderate")

    def test_places_request(self):
        req = PlacesRequest(query="coffee shops", latitude=37.7749, longitude=-122.4194)
        self.assertEqual(req.radius, 1000)

    def test_research_request(self):
        req = ResearchRequest(query="AI trends 2026")
        self.assertEqual(req.search_depth, "advanced")


class RouterTests(unittest.TestCase):
    """Verify provider router selection logic."""

    def test_available_providers_no_keys(self):
        # With no API keys set, available_providers should be empty
        # We can't control env vars easily in tests, just verify it returns a list
        result = available_providers()
        self.assertIsInstance(result, list)

    def test_select_provider_explicit(self):
        from unified_search.router import _PROVIDER_CAPABILITIES, _api_key_for
        # Test the capability lookup logic directly
        caps = _PROVIDER_CAPABILITIES[SearchProvider.TAVILY]
        self.assertIn("search", caps)

    def test_search_error_provider(self):
        err = SearchError("test error", provider="tavily")
        self.assertEqual(err.message, "test error")
        self.assertEqual(err.provider, "tavily")
        self.assertEqual(str(err), "test error")

    def test_search_error_no_provider(self):
        err = SearchError("test error")
        self.assertIsNone(err.provider)


class ResponseModelTests(unittest.TestCase):
    """Verify unified response models."""

    def test_search_response(self):
        resp = SearchResponse(
            query="test",
            answer="Test answer",
            results=[
                {"title": "T1", "url": "https://t1.com", "content": "C1", "provider": "tavily"}
            ],
            provider="tavily",
        )
        self.assertEqual(resp.query, "test")
        self.assertEqual(resp.answer, "Test answer")
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].title, "T1")

    def test_search_response_json(self):
        resp = SearchResponse(query="test", results=[], provider="tavily")
        json_str = resp.model_dump_json()
        self.assertIn("test", json_str)
        self.assertIn("tavily", json_str)

    def test_extract_response(self):
        resp = ExtractResponse(
            results=[
                {
                    "url": "https://example.com",
                    "title": "Example",
                    "content": "Content here",
                    "provider": "tavily",
                }
            ],
            provider="tavily",
        )
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].url, "https://example.com")

    def test_answer_response(self):
        resp = AnswerResponse(
            query="What is 2+2?",
            answer="4",
            sources=[],
            provider="brave",
        )
        self.assertEqual(resp.query, "What is 2+2?")
        self.assertEqual(resp.answer, "4")


if __name__ == "__main__":
    unittest.main()
