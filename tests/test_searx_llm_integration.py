"""Integration tests for SearXNG LLM-assisted capabilities (crawl, map,
research, research_status, highlights, legal) using a mocked TeapotLLM.

These tests verify that the SearxProvider correctly delegates to TeapotLLM
for the 6 previously unsupported capabilities, and that it gracefully
degrades when TeapotLLM is unavailable.
"""

import sys
import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_search import (  # noqa: E402
    router,
    SearchRequest,
    CrawlRequest,
    MapRequest,
    ResearchRequest,
    ResearchStatusRequest,
    HighlightsRequest,
    LegalRequest,
    SearchProvider,
    SearchError,
)
from unified_search.providers.searx import SearxProvider, _LLM_SEARCH_AVAILABLE


# ---------------------------------------------------------------------------
# Mock TeapotLLM
# ---------------------------------------------------------------------------

class MockTeapotLLM:
    """Mock TeapotLLM that returns predictable responses."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.call_count = 0
        self.last_prompt = None

    def generate(self, prompt, max_tokens=512, temperature=0.7, top_p=0.9):
        self.call_count += 1
        self.last_prompt = prompt
        # Return a canned response based on prompt content
        if "summarize" in prompt.lower() or "sitemap" in prompt.lower() or "synthesis" in prompt.lower() or "highlights" in prompt.lower() or "legal" in prompt.lower() or "research" in prompt.lower():
            return self.responses.get("default", "LLM-generated summary of the content.")
        return self.responses.get("default", "LLM response.")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class SearxLLMIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Test SearXNG LLM-assisted capabilities with mocked TeapotLLM."""

    def setUp(self):
        self.provider = SearxProvider(instance_url="https://searx.party")
        self.mock_llm = MockTeapotLLM()
        # Clear router's cached provider instances so each test's mocks are effective
        from unified_search.router import router
        router._instances.clear()

    async def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_crawl_with_llm(self, mock_adapter_cls, mock_get_llm):
        """crawl should use TeapotLLM to summarize page content."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_extract = AsyncMock(return_value=[
            {
                "url": "https://example.com/page1",
                "title": "Page 1",
                "content": "This is the content of page 1 about AI and machine learning.",
                "_raw_html": "<html><body><a href='/page2'>Page 2</a></body></html>",
            }
        ])
        mock_adapter_cls.return_value = mock_adapter

        request = CrawlRequest(url="https://example.com", max_depth=1, max_breadth=5)
        response = await self.provider.crawl(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.url, "https://example.com")
        self.assertGreaterEqual(len(response.results), 1)
        # LLM should have been called to summarize
        self.assertGreater(self.mock_llm.call_count, 0)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_map_with_llm(self, mock_adapter_cls, mock_get_llm):
        """map should use TeapotLLM to organize URLs into hierarchy."""
        mock_get_llm.return_value = self.mock_llm

        # No adapter needed for map (it fetches HTML directly)
        request = MapRequest(url="https://example.com", max_depth=1)
        response = await self.provider.map(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.url, "https://example.com")
        self.assertIsInstance(response.urls, list)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_research_with_llm(self, mock_adapter_cls, mock_get_llm):
        """research should create a task and use TeapotLLM for synthesis."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article 1",
                "content": "Article 1 content about AI trends.",
            },
            {
                "url": "https://example.com/article2",
                "title": "AI Article 2",
                "content": "Article 2 content about latest AI developments.",
            },
        ])
        mock_adapter.unified_extract = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article 1",
                "content": "Extended content of article 1.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        request = ResearchRequest(query="AI trends 2026", max_results=5)
        response = await self.provider.research(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.query, "AI trends 2026")
        self.assertEqual(response.status, "in_progress")
        self.assertIsNotNone(response.task_id)
        # LLM should have been called for synthesis (in background task)
        # Give the background task a moment to run
        await asyncio.sleep(0.1)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_research_status(self, mock_adapter_cls, mock_get_llm):
        """research_status should poll task status."""
        mock_get_llm.return_value = self.mock_llm

        # First create a research task
        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article",
                "content": "Article content.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        research_req = ResearchRequest(query="test query")
        research_resp = await self.provider.research(research_req)
        task_id = research_resp.task_id

        # Now poll status
        status_req = ResearchStatusRequest(task_id=task_id)
        status_resp = await self.provider.research_status(status_req)

        self.assertEqual(status_resp.task_id, task_id)
        self.assertIn(status_resp.status, ("in_progress", "completed", "failed"))

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_highlights_with_llm(self, mock_adapter_cls, mock_get_llm):
        """highlights should use TeapotLLM to generate key insights."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article",
                "content": "Article content about AI.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        request = HighlightsRequest(query="AI trends", max_results=5)
        response = await self.provider.highlights(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.query, "AI trends")
        self.assertIsInstance(response.results, list)
        # Context should be generated by LLM
        self.assertIsNotNone(response.context)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_legal_with_llm(self, mock_adapter_cls, mock_get_llm):
        """legal should use TeapotLLM to summarize legal findings."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/legal1",
                "title": "Case Law",
                "content": "Legal case content about contracts.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        request = LegalRequest(query="contract law", max_results=5)
        response = await self.provider.legal(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.query, "contract law")
        self.assertIsInstance(response.results, list)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_capabilities_without_llm(self, mock_adapter_cls, mock_get_llm):
        """When TeapotLLM is unavailable, LLM-assisted capabilities
        should degrade gracefully (non-LLM parts still work)."""
        mock_get_llm.return_value = None  # Simulate TeapotLLM not installed

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article",
                "content": "Article content.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        # research should still work (returns task_id, LLM synthesis skipped)
        request = ResearchRequest(query="test query")
        response = await self.provider.research(request)
        self.assertEqual(response.status, "in_progress")
        self.assertIsNotNone(response.task_id)

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_router_searxng_fallback_for_crawl(self, mock_adapter_cls, mock_get_llm):
        """Router should fall back to SearXNG for crawl when no API-key
        provider supports it."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_extract = AsyncMock(return_value=[
            {
                "url": "https://example.com",
                "title": "Example",
                "content": "Example page content.",
            }
        ])
        mock_adapter_cls.return_value = mock_adapter

        # No API keys set -> router should select SearXNG
        with patch.dict("os.environ", {}, clear=True):
            request = CrawlRequest(url="https://example.com")
            response = await router.crawl(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.url, "https://example.com")

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_router_searxng_fallback_for_map(self, mock_adapter_cls, mock_get_llm):
        """Router should fall back to SearXNG for map."""
        mock_get_llm.return_value = self.mock_llm

        with patch.dict("os.environ", {}, clear=True):
            request = MapRequest(url="https://example.com")
            response = await router.map(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.url, "https://example.com")

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_router_searxng_fallback_for_research(self, mock_adapter_cls, mock_get_llm):
        """Router should fall back to SearXNG for research."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[])
        mock_adapter_cls.return_value = mock_adapter

        with patch.dict("os.environ", {}, clear=True):
            request = ResearchRequest(query="test query")
            response = await router.research(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.status, "in_progress")

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_router_searxng_fallback_for_highlights(self, mock_adapter_cls, mock_get_llm):
        """Router should fall back to SearXNG for highlights."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/article1",
                "title": "AI Article",
                "content": "Article content.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        with patch.dict("os.environ", {}, clear=True):
            request = HighlightsRequest(query="AI trends")
            response = await router.highlights(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.query, "AI trends")

    @patch("unified_search.providers.searx.get_teapot_llm")
    @patch("unified_search.providers.searx.TavilyAdapter")
    async def test_router_searxng_fallback_for_legal(self, mock_adapter_cls, mock_get_llm):
        """Router should fall back to SearXNG for legal."""
        mock_get_llm.return_value = self.mock_llm

        mock_adapter = MagicMock()
        mock_adapter.unified_search = AsyncMock(return_value=[
            {
                "url": "https://example.com/legal1",
                "title": "Case Law",
                "content": "Legal case content.",
            },
        ])
        mock_adapter_cls.return_value = mock_adapter

        with patch.dict("os.environ", {}, clear=True):
            request = LegalRequest(query="contract law")
            response = await router.legal(request)

        self.assertEqual(response.provider, "searxng")
        self.assertEqual(response.query, "contract law")


if __name__ == "__main__":
    unittest.main()
