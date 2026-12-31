"""Regression tests for --searxng-url auto wiring and stdio pipe shutdown.

``--searxng-url auto`` must not block the MCP stdio handshake: instance
selection fetches the searx.space registry and probes candidates, which can
take tens of seconds. Clients that time out during the handshake kill the
server, which used to end in an ``OSError: [Errno 22] Invalid argument``
traceback on Windows. Selection now runs on a background thread and stdio
pipe failures shut the server down cleanly.
"""

import contextlib
import errno
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main  # noqa: E402
from searxng_mcp.auto_select import AutoSelectionError  # noqa: E402

try:
    from builtins import BaseExceptionGroup  # Python 3.11+
except ImportError:  # pragma: no cover
    BaseExceptionGroup = None


_REQUIRES_EXCEPTION_GROUP = unittest.skipUnless(
    BaseExceptionGroup is not None,
    "ExceptionGroup requires Python 3.11+",
)


class StdioPipeErrorTests(unittest.TestCase):
    """_is_stdio_pipe_error recognizes only closed-pipe transport failures."""

    def test_windows_closed_pipe_errno_22_is_pipe_error(self):
        self.assertTrue(
            main._is_stdio_pipe_error(
                OSError(errno.EINVAL, "Invalid argument")
            )
        )

    def test_epipe_and_ebadf_are_pipe_errors(self):
        self.assertTrue(
            main._is_stdio_pipe_error(OSError(errno.EPIPE, "Broken pipe"))
        )
        self.assertTrue(
            main._is_stdio_pipe_error(
                OSError(errno.EBADF, "Bad file descriptor")
            )
        )

    def test_other_oserror_is_not_pipe_error(self):
        self.assertFalse(
            main._is_stdio_pipe_error(
                OSError(errno.EACCES, "Permission denied")
            )
        )

    def test_non_oserror_is_not_pipe_error(self):
        self.assertFalse(main._is_stdio_pipe_error(ValueError("real bug")))

    def test_interrupt_is_not_pipe_error(self):
        self.assertFalse(main._is_stdio_pipe_error(KeyboardInterrupt()))

    @_REQUIRES_EXCEPTION_GROUP
    def test_exception_group_of_pipe_errors_is_pipe_error(self):
        group = BaseExceptionGroup(
            "unhandled errors in a TaskGroup",
            [OSError(errno.EINVAL, "Invalid argument")],
        )
        self.assertTrue(main._is_stdio_pipe_error(group))

    @_REQUIRES_EXCEPTION_GROUP
    def test_exception_group_with_real_bug_is_not_pipe_error(self):
        group = BaseExceptionGroup(
            "mixed",
            [
                OSError(errno.EINVAL, "Invalid argument"),
                ValueError("real bug"),
            ],
        )
        self.assertFalse(main._is_stdio_pipe_error(group))

    @_REQUIRES_EXCEPTION_GROUP
    def test_nested_exception_groups_are_inspected(self):
        group = BaseExceptionGroup(
            "outer",
            [
                BaseExceptionGroup(
                    "inner",
                    [OSError(errno.EPIPE, "Broken pipe")],
                ),
            ],
        )
        self.assertTrue(main._is_stdio_pipe_error(group))


class AutoSelectionWiringTests(unittest.TestCase):
    """--searxng-url auto defers selection instead of blocking main()."""

    def _invoke_main(self, argv, env=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    main.sys,
                    "argv",
                    ["easy-searxng-mcp-server", *argv],
                )
            )
            stack.enter_context(
                patch.object(main.TavilyAdapter, "configure_tavily_adapter")
            )
            stack.enter_context(
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                )
            )
            if env is not None:
                stack.enter_context(patch.dict(os.environ, env))
            search_port_type = stack.enter_context(
                patch.object(main, "KonnekSearchPort")
            )
            stack.enter_context(patch.object(main, "KonnekMCPServer"))
            start_auto = stack.enter_context(
                patch.object(main, "_start_auto_select_async")
            )
            select_instances = stack.enter_context(
                patch.object(main, "select_instances")
            )
            main.main()
        return search_port_type, start_auto, select_instances

    def test_explicit_url_binds_port_synchronously(self):
        search_port_type, start_auto, select_instances = self._invoke_main(
            ["--searxng-url", "https://example.org/"],
        )

        search_port_type.assert_called_once_with(
            instance_url="https://example.org/",
            enable_bypass=False,
        )
        start_auto.assert_not_called()
        select_instances.assert_not_called()

    def test_default_url_binds_port_synchronously(self):
        search_port_type, start_auto, select_instances = self._invoke_main([])

        search_port_type.assert_called_once_with(
            instance_url="https://searx.party",
            enable_bypass=False,
        )
        start_auto.assert_not_called()
        select_instances.assert_not_called()

    def test_auto_defers_selection_to_background_thread(self):
        search_port_type, start_auto, select_instances = self._invoke_main(
            ["--searxng-url", "auto"],
        )

        search_port_type.assert_called_once_with(enable_bypass=False)
        start_auto.assert_called_once_with(
            search_port_type.return_value,
            False,
            top_n=3,
        )
        select_instances.assert_not_called()

    def test_auto_via_env_var_also_defers(self):
        search_port_type, start_auto, select_instances = self._invoke_main(
            [],
            env={"SEARXNG_URL": "auto"},
        )

        search_port_type.assert_called_once_with(enable_bypass=False)
        start_auto.assert_called_once_with(
            search_port_type.return_value,
            False,
            top_n=3,
        )
        select_instances.assert_not_called()


class AutoSelectionThreadTests(unittest.TestCase):
    """The background thread feeds the deferred search port."""

    def test_selection_result_becomes_instance_url(self):
        port = MagicMock()
        with patch.object(
            main,
            "select_instances",
            return_value=["https://picked.example/"],
        ) as select_instances:
            thread = main._start_auto_select_async(port, enable_bypass=True)
            thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        select_instances.assert_called_once_with(top_n=3, enable_bypass=True)
        port.set_instance_url.assert_called_once_with(
            "https://picked.example/"
        )
        port.set_startup_error.assert_not_called()

    def test_selection_failure_becomes_startup_error(self):
        port = MagicMock()
        failure = AutoSelectionError("nothing conforms")
        with patch.object(
            main,
            "select_instances",
            side_effect=failure,
        ):
            thread = main._start_auto_select_async(port, enable_bypass=False)
            thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        port.set_startup_error.assert_called_once_with(failure)
        port.set_instance_url.assert_not_called()


class StdioHandshakeTests(unittest.TestCase):
    """The stdio transport starts before the SearXNG backend is ready."""

    class FakeStdio:
        async def __aenter__(self):
            return None, None

        async def __aexit__(self, exc_type, exc, traceback):
            return None

    def test_stdio_run_starts_before_auto_selection_finishes(self):
        selection_started = threading.Event()
        release_selection = threading.Event()
        selection_finished = threading.Event()
        stdio_running = threading.Event()
        picked_url = "https://picked.example/"

        def slow_select(enable_bypass=False, top_n=3):
            selection_started.set()
            try:
                if not release_selection.wait(timeout=5):
                    raise RuntimeError("Test did not release auto selection")
                return [picked_url]
            finally:
                selection_finished.set()

        class FakeMCPServer:
            def __init__(self, search_port):
                self.server = self

            def create_initialization_options(self):
                return {}

            async def run(self, read_stream, write_stream, options):
                if not selection_started.is_set():
                    raise AssertionError("Auto selection was not launched")
                if release_selection.is_set():
                    raise AssertionError("MCP waited for auto selection")
                stdio_running.set()

        with (
            patch.object(
                main.sys,
                "argv",
                ["easy-searxng-mcp-server", "--searxng-url", "auto"],
            ),
            patch.object(main.TavilyAdapter, "configure_tavily_adapter"),
            patch.object(main, "select_instances", side_effect=slow_select),
            patch.object(main, "KonnekMCPServer", FakeMCPServer),
            patch.object(
                main,
                "stdio_server",
                return_value=StdioHandshakeTests.FakeStdio(),
            ),
        ):
            try:
                main.main()
            finally:
                release_selection.set()

        self.assertTrue(selection_finished.wait(timeout=5))
        self.assertTrue(stdio_running.is_set())

    @_REQUIRES_EXCEPTION_GROUP
    def test_closed_stdio_pipe_shuts_down_cleanly(self):
        ran = threading.Event()

        class PipeErrorMCPServer:
            def __init__(self, search_port):
                self.server = self

            def create_initialization_options(self):
                return {}

            async def run(self, read_stream, write_stream, options):
                ran.set()
                # What anyio raises when the MCP client closes (or crashes)
                # the stdout pipe mid-write on Windows.
                raise BaseExceptionGroup(
                    "unhandled errors in a TaskGroup",
                    [OSError(errno.EINVAL, "Invalid argument")],
                )

        with (
            patch.object(
                main.sys,
                "argv",
                ["easy-searxng-mcp-server",
                 "--searxng-url", "https://example.org/"],
            ),
            patch.object(main.TavilyAdapter, "configure_tavily_adapter"),
            patch.object(main, "KonnekMCPServer", PipeErrorMCPServer),
            patch.object(
                main,
                "stdio_server",
                return_value=StdioHandshakeTests.FakeStdio(),
            ),
        ):
            main.main()  # Must not raise.

        self.assertTrue(ran.is_set())


if __name__ == "__main__":
    unittest.main()
