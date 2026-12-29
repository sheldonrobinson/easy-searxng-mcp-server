"""Unit tests for automatic SearXNG instance selection."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from searxng_mcp import auto_select  # noqa: E402
REGISTRY = {
    "https://dead.example/": {"http": {"status_code": 500}, "version": "1"},
    "https://nover.example/": {"http": {"status_code": 200}},
    "http://abcxyz.onion/": {"http": {"status_code": 200}, "version": "1"},
    "https://us-aplus.example/": {
        "http": {"status_code": 200, "grade": "A+", "score": 115},
        "version": "2026.1",
        "network": {"ips": {"192.0.2.11": {}}},
        "timing": {"search": {"load": {"median": 0.9}}},
    },
    "https://us-a.example/": {
        "http": {"status_code": 200, "grade": "A", "score": 100},
        "version": "2026.1",
        "network": {"ips": {"192.0.2.10": {}}},
        "timing": {"search": {"load": {"median": 0.5}}},
    },
    "https://ca-b.example/": {
        "http": {"status_code": 200, "grade": "B", "score": 80},
        "version": "2026.1",
        "network": {"ips": {"192.0.2.12": {}}},
        "timing": {"search": {"load": {"median": 0.2}}},
    },
    "https://de-d.example/": {
        "http": {"status_code": 200, "grade": "D", "score": 30},
        "version": "2026.1",
        "network": {"ips": {"192.0.2.13": {}}},
        "timing": {"search": {"load": {"median": 0.1}}},
    },
}


def _nothing_local(_url):
    return False


class CandidatesFromRegistryTests(unittest.TestCase):
    def test_filters_and_normalizes(self):
        candidates = auto_select.candidates_from_registry(REGISTRY)
        by_url = {c["url"]: c for c in candidates}

        self.assertNotIn("https://dead.example/", by_url)
        self.assertNotIn("https://nover.example/", by_url)
        self.assertNotIn("http://abcxyz.onion/", by_url)
        self.assertEqual(len(by_url), 4)

        self.assertEqual(by_url["https://us-aplus.example"]["grade_rank"], 5)
        self.assertEqual(by_url["https://ca-b.example"]["geo_key"],
                         "192.0.2.12")
        self.assertAlmostEqual(
            by_url["https://ca-b.example"]["timing_load"], 0.2)
        self.assertEqual(by_url["https://us-a.example"]["country"], None)

    def test_timing_falls_back_to_all_median(self):
        info = {"timing": {"search": {"all": {"median": 0.7}}}}
        self.assertAlmostEqual(auto_select._timing_load(info), 0.7)
        self.assertEqual(auto_select._timing_load({}), 999.0)

    def test_grade_rank(self):
        self.assertEqual(auto_select._grade_rank("A+"), 5)
        self.assertEqual(auto_select._grade_rank("a"), 4)
        self.assertEqual(auto_select._grade_rank(None), 0)
        self.assertEqual(auto_select._grade_rank("weird"), 0)


class RankKeyTests(unittest.TestCase):
    def test_grade_beats_latency(self):
        lower = {"grade_rank": 5, "latency": 0.2, "timing_load": 0.5,
                 "score": 100}
        higher = {"grade_rank": 4, "latency": 0.01, "timing_load": 0.5,
                  "score": 115}
        self.assertLess(auto_select._rank_key(lower),
                        auto_select._rank_key(higher))

    def test_latency_breaks_grade_ties(self):
        near = {"grade_rank": 4, "latency": 0.01, "timing_load": 0.5,
                "score": 100}
        far = {"grade_rank": 4, "latency": 0.5, "timing_load": 0.1,
               "score": 100}
        self.assertLess(auto_select._rank_key(near), auto_select._rank_key(far))

    def test_missing_latency_sorts_last_within_grade(self):
        near = {"grade_rank": 4, "latency": 0.01, "timing_load": 0.9,
                "score": 100}
        unknown = {"grade_rank": 4, "latency": None, "timing_load": 0.1,
                   "score": 100}
        self.assertLess(auto_select._rank_key(near),
                        auto_select._rank_key(unknown))


class SelectInstanceTests(unittest.TestCase):
    def test_local_instance_wins_without_registry(self):
        fetched = []

        def registry_fetch():
            fetched.append(True)
            return {}

        url = auto_select.select_instance(
            enable_bypass=False,
            local_probe=lambda u: True,
            registry_fetch=registry_fetch,
            country_lookup=lambda: None,
        )
        self.assertEqual(url, "http://127.0.0.1:11888")
        self.assertEqual(fetched, [])

    def test_region_match_beats_higher_grade(self):
        def registry_fetch():
            return REGISTRY

        def batch(geo_keys):
            return {key: ("CA" if key == "192.0.2.12" else "US")
                    for key in geo_keys}

        url = auto_select.select_instance(
            enable_bypass=False,
            local_probe=_nothing_local,
            registry_fetch=registry_fetch,
            country_lookup=lambda: "CA",
            batch_country_lookup=batch,
            latency_fn=lambda url: 0.05,
            probe_fn=lambda url: "ok",
        )
        self.assertEqual(url, "https://ca-b.example")

    def test_bypass_disabled_skips_challenge_instances(self):
        def registry_fetch():
            return REGISTRY

        def probe_fn(url):
            return "anubis" if "aplus" in url else "ok"

        url = auto_select.select_instance(
            enable_bypass=False,
            local_probe=_nothing_local,
            registry_fetch=registry_fetch,
            country_lookup=lambda: None,
            latency_fn=lambda url: 0.1,
            probe_fn=probe_fn,
        )
        self.assertEqual(url, "https://us-a.example")

    def test_bypass_enabled_accepts_challenge_instances(self):
        def registry_fetch():
            return REGISTRY

        def probe_fn(url):
            return "anubis" if "aplus" in url else "ok"

        url = auto_select.select_instance(
            enable_bypass=True,
            local_probe=_nothing_local,
            registry_fetch=registry_fetch,
            country_lookup=lambda: None,
            latency_fn=lambda url: 0.1,
            probe_fn=probe_fn,
        )
        self.assertEqual(url, "https://us-aplus.example")

    def test_quick_check_never_selected(self):
        def registry_fetch():
            return REGISTRY

        def probe_fn(url):
            return "quick-check" if "aplus" in url else "ok"

        url = auto_select.select_instance(
            enable_bypass=True,
            local_probe=_nothing_local,
            registry_fetch=registry_fetch,
            country_lookup=lambda: None,
            latency_fn=lambda url: 0.1,
            probe_fn=probe_fn,
        )
        self.assertEqual(url, "https://us-a.example")

    def test_falls_back_to_other_regions(self):
        def registry_fetch():
            return REGISTRY

        def batch(geo_keys):
            return {key: ("CA" if key == "192.0.2.12" else "US")
                    for key in geo_keys}

        def probe_fn(url):
            return "unusable" if "ca-b" in url else "ok"

        url = auto_select.select_instance(
            enable_bypass=False,
            local_probe=_nothing_local,
            registry_fetch=registry_fetch,
            country_lookup=lambda: "CA",
            batch_country_lookup=batch,
            latency_fn=lambda url: 0.1,
            probe_fn=probe_fn,
        )
        self.assertEqual(url, "https://us-aplus.example")

    def test_raises_when_nothing_conforms(self):
        with self.assertRaises(auto_select.AutoSelectionError):
            auto_select.select_instance(
                enable_bypass=False,
                local_probe=_nothing_local,
                registry_fetch=lambda: REGISTRY,
                country_lookup=lambda: None,
                latency_fn=lambda url: 0.1,
                probe_fn=lambda url: "unusable",
            )

    def test_raises_on_registry_failure(self):
        def broken_fetch():
            raise OSError("network down")

        with self.assertRaises(auto_select.AutoSelectionError):
            auto_select.select_instance(
                enable_bypass=False,
                local_probe=_nothing_local,
                registry_fetch=broken_fetch,
                country_lookup=lambda: None,
            )


class NetworkHelperTests(unittest.TestCase):
    def test_user_country_success(self):
        payload = b'{"status": "success", "countryCode": "US"}'
        with patch.object(auto_select, "_region_from_system",
                          return_value=None), patch.object(
                auto_select, "_http_get", return_value=payload):
            self.assertEqual(auto_select.user_country(), "US")

    def test_user_country_failure_returns_none(self):
        with patch.object(auto_select, "_region_from_system",
                          return_value=None), patch.object(
                auto_select, "_http_get",
                side_effect=OSError("no network")):
            self.assertIsNone(auto_select.user_country())

    def test_user_country_prefers_system_signal(self):
        with patch.object(auto_select, "_region_from_system",
                          return_value="CA"), patch.object(
                auto_select, "_http_get") as http_get:
            self.assertEqual(auto_select.user_country(), "CA")
            http_get.assert_not_called()

    def test_region_from_system_windows_geoid(self):
        with patch.object(sys, "platform", "win32"), patch.object(
                auto_select, "_windows_device_region_geoid",
                return_value=244), patch.object(
                auto_select, "_windows_geoid_to_iso2", return_value="US"):
            self.assertEqual(auto_select._region_from_system(), "US")

    def test_region_from_system_timezone_fallback(self):
        with patch.object(sys, "platform", "linux"), patch.object(
                auto_select, "_system_timezone_name",
                return_value="Europe/Berlin"):
            self.assertEqual(auto_select._region_from_system(), "DE")
        self.assertEqual(
            auto_select._TIMEZONE_COUNTRY["europe/london"], "GB")
        self.assertEqual(
            auto_select._TIMEZONE_COUNTRY["eastern standard time"], "US")
        self.assertNotIn("w. europe standard time",
                         auto_select._TIMEZONE_COUNTRY)

    def test_lookup_countries_maps_results(self):
        payload = (b'[{"status": "success", "countryCode": "DE", '
                   b'"query": "192.0.2.13"}]')
        with patch.object(auto_select, "_http_get", return_value=payload):
            result = auto_select.lookup_countries(
                ["192.0.2.13", "192.0.2.99"])
        self.assertEqual(result.get("192.0.2.13"), "DE")
        self.assertNotIn("192.0.2.99", result)

    def test_probe_local_healthz_answers(self):
        with patch.object(auto_select, "_http_get", return_value=b"OK"):
            self.assertTrue(
                auto_select._probe_local("http://127.0.0.1:11888"))

    def test_probe_local_search_fallback_without_healthz(self):
        import urllib.error

        def http_get(url, timeout, data=None, headers=None):
            if url.endswith("healthz"):
                raise urllib.error.HTTPError(
                    url, 404, "Not Found", {}, __import__("io").BytesIO(b""))
            return b'{"results": [{"title": "x"}]}'

        with patch.object(auto_select, "_http_get", side_effect=http_get):
            self.assertTrue(
                auto_select._probe_local("http://127.0.0.1:11888"))

    def test_probe_local_rejects_random_app(self):
        with patch.object(auto_select, "_http_get",
                          side_effect=OSError("refused")):
            self.assertFalse(
                auto_select._probe_local("http://127.0.0.1:11888"))

    def test_probe_instance_verdicts(self):
        cases = [
            (b'{"results": []}', "ok"),
            (b'<html><div id="results">x</div></html>', "ok"),
            (b'<title>Making sure you are not a bot</title>'
             b'<script id="anubis_challenge">{}</script>', "anubis"),
            (b'<title>Quick check</title>/__google/vnc_lite.html',
             "quick-check"),
            (b'<html><body>homepage</body></html>', "unusable"),
        ]
        for payload, expected in cases:
            with patch.object(auto_select, "_http_get",
                              return_value=payload):
                self.assertEqual(
                    auto_select.probe_instance("https://inst.example/"),
                    expected,
                    msg=payload[:40],
                )

    def test_probe_instance_healthz_short_circuits_dead_host(self):
        with patch.object(auto_select, "_http_get",
                          side_effect=OSError("refused")) as http_get:
            self.assertEqual(
                auto_select.probe_instance("https://dead.example/"),
                "unusable",
            )
        # Only the health check was spent on the dead host.
        http_get.assert_called_once()

    def test_probe_instance_challenge_on_http_error(self):
        import urllib.error

        def http_get(url, timeout, data=None, headers=None):
            raise urllib.error.HTTPError(
                url, 503, "Service Unavailable", {},
                __import__("io").BytesIO(
                    b'<title>Making sure you are not a bot</title>'
                    b'<script id="anubis_challenge">{}</script>'))

        with patch.object(auto_select, "_http_get", side_effect=http_get):
            self.assertEqual(
                auto_select.probe_instance("https://inst.example/"),
                "anubis",
            )


if __name__ == "__main__":
    unittest.main()
