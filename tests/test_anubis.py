"""Unit tests for the Anubis challenge solver's pass-challenge request."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from searxng_mcp import anubis  # noqa: E402


class RedirOfTests(unittest.TestCase):
    """Anubis binds the auth cookie to the redir path (JWT "restriction")."""

    def test_search_path_with_query_is_used_verbatim(self):
        self.assertEqual(
            anubis._redir_of("https://inst.example/search?q=test&format=json"),
            "/search?q=test&format=json",
        )

    def test_path_without_query(self):
        self.assertEqual(
            anubis._redir_of("https://inst.example/about"), "/about"
        )

    def test_root_falls_back_to_slash(self):
        self.assertEqual(anubis._redir_of("https://inst.example"), "/")
        self.assertEqual(anubis._redir_of("https://inst.example/"), "/")


CHALLENGE_BODY = (
    "<!doctype html><html><head>"
    "<title>Making sure you&#39;re not a bot!</title></head><body>"
    '<script id="anubis_challenge" type="application/json">'
    '{"rules":{"algorithm":"fast","difficulty":1},"challenge":'
    '{"id":"test-challenge-id","method":"fast","randomData":"cafebabe"}}'
    "</script></body></html>"
)


class _FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    def read(self):
        return self._body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _FakeOpener:
    """Stands in for the openers solve_cookie builds; records requests."""

    def __init__(self, script, requests):
        self.script = script
        self.requests = requests

    def open(self, req, timeout=30):
        self.requests.append(req)
        status, body = self.script.pop(0)
        return _FakeResponse(status, body)


class PassChallengeRequestTests(unittest.TestCase):
    """solve_cookie must bind redir to the request path being solved."""

    def test_pass_challenge_url_binds_redir_to_request_path(self):
        requests = []
        openers = []

        def make_opener(*_handlers):
            if not openers:
                # First opener (follows redirects): serves the challenge
                # page for the initial fetch.
                opener = _FakeOpener([(200, CHALLENGE_BODY)], requests)
            else:
                # No-redirect opener: receives the pass-challenge submit.
                opener = _FakeOpener([(200, "")], requests)
            openers.append(opener)
            return opener

        with patch.object(
            anubis.urllib.request, "build_opener", side_effect=make_opener
        ), patch.object(
            anubis, "_cookie_from_jar", return_value="techaro.lol-anubis-auth=fake"
        ), patch.object(
            anubis.time, "sleep"
        ):
            cookie = anubis.solve_cookie(
                "https://inst.example/search?q=test&format=json"
            )

        self.assertEqual(cookie, "techaro.lol-anubis-auth=fake")
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            requests[0].full_url,
            "https://inst.example/search?q=test&format=json",
        )
        pc_url = requests[1].full_url
        self.assertIn(
            "https://inst.example/.within.website/x/cmd/anubis/api/"
            "pass-challenge",
            pc_url,
        )
        query = parse_qs(urlsplit(pc_url).query)
        self.assertEqual(query["id"], ["test-challenge-id"])
        # Regression: redir must be the request path, not "/" -- Anubis
        # binds the auth cookie to it (the JWT "restriction" claim), so a
        # cookie minted for "/" never clears the /search challenge.
        self.assertEqual(query["redir"], ["/search?q=test&format=json"])
        self.assertIn("nonce", query)
        self.assertIn("response", query)
        self.assertGreaterEqual(int(query["elapsedTime"][0]), 1000)


if __name__ == "__main__":
    unittest.main()
