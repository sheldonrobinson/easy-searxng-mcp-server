"""Regression tests for the embedded SearXNG configuration."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from urllib.parse import urlsplit

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main  # noqa: E402


class EmbeddedSearXNGSettingsTests(unittest.TestCase):
    def _invoke_main(self, argv, embedded_url):
        with (
            patch.object(main.sys, "argv", argv),
            patch.object(main.TavilyAdapter, "configure_tavily_adapter"),
            patch.object(main, "_start_embedded_searxng") as start_embedded,
            patch.object(main, "KonnekSearchPort") as search_port_type,
            patch.object(main, "KonnekMCPServer"),
            patch.object(
                main.asyncio,
                "run",
                side_effect=lambda coroutine: coroutine.close(),
            ),
        ):
            start_embedded.return_value = embedded_url
            main.main()

        return start_embedded, search_port_type

    def test_embedded_settings_enable_json_search(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            settings_path = main._write_embedded_settings(
                "127.0.0.1",
                11999,
                Path(temp_dir),
            )
            settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))

        self.assertIn("json", settings["search"]["formats"])
        self.assertEqual(settings["server"]["bind_address"], "127.0.0.1")
        self.assertEqual(settings["server"]["port"], 11999)
        self.assertEqual(settings["server"]["method"], "GET")
        self.assertFalse(settings["server"]["limiter"])
        self.assertNotEqual(
            settings["server"]["secret_key"],
            "konnek-searxng-local-key-change-for-production",
        )
        self.assertGreaterEqual(len(settings["server"]["secret_key"]), 64)

    def test_embedded_mode_starts_searxng_backend(self):
        embedded_url = "http://127.0.0.1:11999"
        start_embedded, search_port_type = self._invoke_main(
            [
                "easy-searxng-mcp-server",
                "--embedded",
                "--sxng-port",
                "11999",
            ],
            embedded_url,
        )

        start_embedded.assert_called_once_with("127.0.0.1", 11999)
        search_port_type.assert_called_once_with(instance_url=embedded_url)

    def test_embedded_mode_uses_ephemeral_port_by_default(self):
        embedded_url = "http://127.0.0.1:49152"
        start_embedded, search_port_type = self._invoke_main(
            ["easy-searxng-mcp-server", "--embedded"],
            embedded_url,
        )

        start_embedded.assert_called_once_with("127.0.0.1", 0)
        search_port_type.assert_called_once_with(instance_url=embedded_url)

    def test_ephemeral_ports_allow_multiple_embedded_servers(self):
        def health_app(environ, start_response):
            start_response("200 OK", [("Content-Type", "text/plain")])
            return [b"OK"]

        fake_webapp = ModuleType("searx.webapp")
        fake_webapp.app = health_app
        cleanup_callbacks = []

        def capture_cleanup(callback, *args, **kwargs):
            cleanup_callbacks.append((callback, args, kwargs))
            return callback

        with (
            patch.dict(sys.modules, {"searx.webapp": fake_webapp}),
            patch.dict(os.environ, {}, clear=False),
            patch("atexit.register", side_effect=capture_cleanup),
        ):
            try:
                first_url = main._start_embedded_searxng("127.0.0.1", 0)
                second_url = main._start_embedded_searxng("127.0.0.1", 0)
            finally:
                for callback, args, kwargs in reversed(cleanup_callbacks):
                    callback(*args, **kwargs)

        first_port = urlsplit(first_url).port
        second_port = urlsplit(second_url).port
        self.assertIsNotNone(first_port)
        self.assertIsNotNone(second_port)
        self.assertNotEqual(first_port, 0)
        self.assertNotEqual(second_port, 0)
        self.assertNotEqual(first_port, second_port)


if __name__ == "__main__":
    unittest.main()
