"""Regression tests for the embedded SearXNG configuration."""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from urllib.parse import urlsplit

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main  # noqa: E402


class EmbeddedSearXNGSettingsTests(unittest.TestCase):
    def _invoke_main(self, argv):
        with (
            patch.object(main.sys, "argv", argv),
            patch.object(main.TavilyAdapter, "configure_tavily_adapter"),
            patch.object(main, "_start_embedded_searxng_async") as start_embedded,
            patch.object(main, "KonnekSearchPort") as search_port_type,
            patch.object(main, "KonnekMCPServer"),
            patch.object(
                main.asyncio,
                "run",
                side_effect=lambda coroutine: coroutine.close(),
            ),
        ):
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
        start_embedded, search_port_type = self._invoke_main(
            [
                "easy-searxng-mcp-server",
                "--embedded",
                "--sxng-port",
                "11999",
            ],
        )

        search_port_type.assert_called_once_with(enable_bypass=False)
        start_embedded.assert_called_once_with(
            "127.0.0.1",
            11999,
            search_port_type.return_value,
        )

    def test_embedded_mode_uses_ephemeral_port_by_default(self):
        start_embedded, search_port_type = self._invoke_main(
            ["easy-searxng-mcp-server", "--embedded"],
        )

        search_port_type.assert_called_once_with(enable_bypass=False)
        start_embedded.assert_called_once_with(
            "127.0.0.1",
            0,
            search_port_type.return_value,
        )

    def test_async_startup_propagates_actual_bound_url(self):
        embedded_url = "http://127.0.0.1:49152"
        with (
            patch.object(main, "_start_embedded_searxng", return_value=embedded_url),
            patch.object(main, "KonnekSearchPort") as search_port_type,
        ):
            search_port = search_port_type.return_value
            thread = main._start_embedded_searxng_async(
                "127.0.0.1",
                0,
                search_port,
            )
            thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        search_port.set_instance_url.assert_called_once_with(embedded_url)
        search_port.set_startup_error.assert_not_called()

    def test_stdio_run_starts_before_embedded_backend_is_ready(self):
        startup_started = threading.Event()
        release_startup = threading.Event()
        startup_finished = threading.Event()
        stdio_running = threading.Event()
        embedded_url = "http://127.0.0.1:49152"

        def slow_start(host, port):
            startup_started.set()
            try:
                if not release_startup.wait(timeout=5):
                    raise RuntimeError("Test did not release embedded startup")
                return embedded_url
            finally:
                startup_finished.set()

        class FakeStdio:
            async def __aenter__(self):
                return None, None

            async def __aexit__(self, exc_type, exc, traceback):
                return None

        class FakeMCPServer:
            def __init__(self, search_port):
                self.server = self

            def create_initialization_options(self):
                return {}

            async def run(self, read_stream, write_stream, options):
                if not startup_started.is_set():
                    raise AssertionError("Embedded startup was not launched")
                if release_startup.is_set():
                    raise AssertionError("MCP waited for embedded startup")
                stdio_running.set()

        with (
            patch.object(
                main.sys,
                "argv",
                ["easy-searxng-mcp-server", "--embedded"],
            ),
            patch.object(main.TavilyAdapter, "configure_tavily_adapter"),
            patch.object(main, "_start_embedded_searxng", side_effect=slow_start),
            patch.object(main, "KonnekMCPServer", FakeMCPServer),
            patch.object(main, "stdio_server", return_value=FakeStdio()),
        ):
            try:
                main.main()
            finally:
                release_startup.set()

        self.assertTrue(startup_finished.wait(timeout=5))
        self.assertTrue(stdio_running.is_set())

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
