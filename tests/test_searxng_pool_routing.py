"""Tests for the SearXNG provider instance pool and router pool wiring.

Covers round-robin load balancing, cooldown-based failover on SearchError,
top_n trimming, and the router's pool invalidation of a previously cached
SearXNG provider.
"""

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_search import SearchProvider, SearchError  # noqa: E402
from unified_search.providers.searx import SearxProvider  # noqa: E402
from unified_search.router import ProviderRouter  # noqa: E402


class SearxPoolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = SearxProvider(
            instance_url="https://primary.example",
            instance_urls=[
                "https://i1.example",
                "https://i2.example",
                "https://i3.example",
                "https://i4.example",
            ],
            top_n=3,
        )

    def test_pool_trimmed_to_top_n(self):
        self.assertEqual(
            self.provider._pool_urls,
            ["https://i1.example", "https://i2.example", "https://i3.example"],
        )
        self.assertEqual(self.provider._pool_urls[0], "https://i1.example")

    def test_comma_separated_pool_string(self):
        provider = SearxProvider(
            instance_urls="https://a.example, https://b.example ,  https://c.example,https://d.example",
            top_n=2,
        )
        self.assertEqual(provider._pool_urls, ["https://a.example", "https://b.example"])

    def test_invalid_top_n_defaults_to_three(self):
        provider = SearxProvider(instance_urls=["https://x.example"], top_n="not-a-number")
        self.assertEqual(provider._pool_urls, ["https://x.example"])

    async def test_round_robin_load_balancing(self):
        picked = [await self.provider._pick_adapter() for _ in range(6)]
        urls = [url for url, _ in picked]
        self.assertEqual(
            urls,
            [
                "https://i1.example",
                "https://i2.example",
                "https://i3.example",
                "https://i1.example",
                "https://i2.example",
                "https://i3.example",
            ],
        )

    async def test_cooldown_member_skipped_until_expiry(self):
        self.provider._mark_failed("https://i1.example")
        urls = [(await self.provider._pick_adapter())[0] for _ in range(3)]
        self.assertNotIn("https://i1.example", urls[:1])
        self.assertIn("https://i2.example", urls)
        # Cooldown expired -> member eligible again.
        self.provider._failed_until["https://i1.example"] = time.time() - 1
        self.provider._rr_index = 0
        url = (await self.provider._pick_adapter())[0]
        self.assertEqual(url, "https://i1.example")

    async def test_call_adapter_fails_over_on_search_error(self):
        good = AsyncMock(return_value="ok")
        bad = AsyncMock(side_effect=SearchError("HTTP 429", provider="searxng"))
        adapter_i1 = MagicMock()
        adapter_i1.unified_search = bad
        adapter_i2 = MagicMock()
        adapter_i2.unified_search = good
        self.provider._adapters = {
            "https://i1.example": adapter_i1,
            "https://i2.example": adapter_i2,
            "https://i3.example": adapter_i2,
        }
        result = await self.provider._call_adapter("unified_search", "query")
        self.assertEqual(result, "ok")
        self.assertTrue(self.provider._failed_until["https://i1.example"] > time.time())

    async def test_call_adapter_raises_when_all_members_fail(self):
        bad = AsyncMock(side_effect=SearchError("HTTP 429", provider="searxng"))
        for url in self.provider._pool_urls:
            adapter = MagicMock()
            adapter.unified_search = bad
            self.provider._adapters[url] = adapter
        with self.assertRaises(SearchError):
            await self.provider._call_adapter("unified_search", "query")


class RouterPoolWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_configure_searxng_pool_rebuilds_cached_provider(self):
        router = ProviderRouter()
        router.configure_searxng_pool(["https://a.example"], 1)
        first = await router._get_provider(SearchProvider.SEARXNG)
        self.assertEqual(first._pool_urls, ["https://a.example"])

        router.configure_searxng_pool(["https://b.example", "https://c.example"], 2)
        second = await router._get_provider(SearchProvider.SEARXNG)
        self.assertIsNot(first, second)
        self.assertEqual(second._pool_urls, ["https://b.example", "https://c.example"])

    async def test_configure_searxng_pool_trims_and_cleans(self):
        router = ProviderRouter()
        router.configure_searxng_pool([" https://x.example ", "", "https://y.example"], 5)
        self.assertEqual(router._searxng_pool_urls, ["https://x.example", "https://y.example"])
        self.assertEqual(router._searxng_top_n, 5)


if __name__ == "__main__":
    unittest.main()
