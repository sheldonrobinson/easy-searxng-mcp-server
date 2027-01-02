"""Regression tests for the legacy stdio handshake guard.

Legacy MCP stdio clients (goose/rmcp, Warp) pipeline ``server/discover``
(id 0) *before* ``initialize`` (id 1) and dispatch responses in receive
order. The guard in ``common.handshake_guard`` buffers pre-initialize
requests until ``initialize`` has been forwarded, so the initialize
response is always written first on the stdio wire; otherwise the client
aborts the handshake with "conflict initialized response id: expected 1,
got 0" (upstream report: warpdotdev/warp#16960).

goose/rmcp sends its discover probe WITH the 2026-07-28 ``_meta``
envelope, so the guard buffers envelope-carrying requests too — the
connection negotiates the legacy era (initialize is forwarded first) and
the enveloped probe is answered with ``-32600`` INVALID_REQUEST *after*
the initialize response, which rmcp tolerates. A peer that never sends
``initialize`` (a pure 2026-07-28 probe) pays one hold timeout, after
which the probe is answered as a modern-era request.

On legacy-era connections the SDK answers ``server/discover`` with a
``-32601`` "Method not found" by design (the monolith validation ladder
rejects it before any handler runs); the important invariant is the order
in which those responses are written, not their payload.
"""

import sys
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import anyio
from mcp import types as mcp_types
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from main import KonnekMCPServer  # noqa: E402
from common.handshake_guard import buffer_pre_initialize_requests  # noqa: E402
from searxng_mcp.adapters import SearchResult, SearchResultCollection  # noqa: E402
from searxng_mcp.client import SearchPort  # noqa: E402

MODERN_PROTOCOL_VERSION = "2026-07-28"
PROTOCOL_VERSION_META = "io.modelcontextprotocol/protocolVersion"
CLIENT_CAPABILITIES_META = "io.modelcontextprotocol/clientCapabilities"
METHOD_NOT_FOUND = -32601
INVALID_REQUEST = -32600

INITIALIZE_PARAMS = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "test-client", "version": "0.0.0"},
}


class FakeSearchPort(SearchPort):
    """Return a deterministic result without requiring a SearXNG instance."""

    async def search(self, query, parameters):
        return SearchResultCollection(
            results=[
                SearchResult(
                    title="Riemann Hypothesis",
                    url="https://example.test/riemann",
                    content="A deterministic test search result.",
                )
            ]
        )


def _request(request_id, method, params):
    return mcp_types.JSONRPCRequest(
        jsonrpc="2.0",
        id=request_id,
        method=method,
        params=params,
    )


def _enveloped(request_id, method):
    return _request(
        request_id,
        method,
        {
            "_meta": {
                PROTOCOL_VERSION_META: MODERN_PROTOCOL_VERSION,
                CLIENT_CAPABILITIES_META: {},
            }
        },
    )


async def _receive(stream, seconds):
    with anyio.move_on_after(seconds):
        return await stream.receive()
    raise AssertionError(f"timed out after {seconds}s waiting for a response")


class StdioHandshakeGuardTests(IsolatedAsyncioTestCase):
    async def _start_guarded_server(self, streams, hold_seconds=1.0):
        server_read, server_write = streams
        konnek = KonnekMCPServer(search_port=FakeSearchPort())
        guarded_read = buffer_pre_initialize_requests(server_read, hold_seconds)
        return konnek, guarded_read, server_write

    async def test_pipelined_discover_then_initialize_answers_initialize_first(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    # Pipeline discover (id 0) before initialize (id 1),
                    # mirroring goose/rmcp's probe order.
                    await client_write.send(
                        SessionMessage(_request(0, "server/discover", {}))
                    )
                    await client_write.send(
                        SessionMessage(_request(1, "initialize", INITIALIZE_PARAMS))
                    )
                    first = await _receive(client_read, 5.0)
                    second = await _receive(client_read, 5.0)
                    self.assertIsInstance(first.message, mcp_types.JSONRPCResponse)
                    self.assertEqual(first.message.id, 1)
                    self.assertIsInstance(first.message.result, dict)
                    # The legacy-era answer to discover is the SDK's designed
                    # "Method not found"; what matters is that it arrives
                    # after the initialize response.
                    self.assertIsInstance(second.message, mcp_types.JSONRPCError)
                    self.assertEqual(second.message.id, 0)
                    self.assertEqual(second.message.error.code, METHOD_NOT_FOUND)
                finally:
                    task_group.cancel_scope.cancel()

    async def test_enveloped_discover_does_not_overtake_initialize(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    # goose/rmcp sends its discover probe WITH the
                    # 2026-07-28 envelope, pipelined ahead of initialize.
                    # The initialize response must still be written first;
                    # the envelope is rejected on the legacy connection
                    # AFTER initialize, which rmcp tolerates.
                    await client_write.send(
                        SessionMessage(_enveloped(0, "server/discover"))
                    )
                    await client_write.send(
                        SessionMessage(_request(1, "initialize", INITIALIZE_PARAMS))
                    )
                    first = await _receive(client_read, 5.0)
                    second = await _receive(client_read, 5.0)
                    self.assertIsInstance(first.message, mcp_types.JSONRPCResponse)
                    self.assertEqual(first.message.id, 1)
                    self.assertIsInstance(second.message, mcp_types.JSONRPCError)
                    self.assertEqual(second.message.id, 0)
                    self.assertEqual(second.message.error.code, INVALID_REQUEST)
                finally:
                    task_group.cancel_scope.cancel()

    async def test_pipelined_requests_do_not_overtake_initialize(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    await client_write.send(
                        SessionMessage(_request(0, "server/discover", {}))
                    )
                    await client_write.send(
                        SessionMessage(_request(2, "tools/list", {}))
                    )
                    await client_write.send(
                        SessionMessage(_request(1, "initialize", INITIALIZE_PARAMS))
                    )
                    responses = {}
                    for _ in range(3):
                        item = await _receive(client_read, 5.0)
                        responses[item.message.id] = item.message
                    ordered = list(responses)
                    self.assertEqual(ordered[0], 1)
                    self.assertEqual(set(ordered), {0, 1, 2})
                finally:
                    task_group.cancel_scope.cancel()

    async def test_probe_without_initialize_is_answered_after_timeout(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams, hold_seconds=0.3
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    # A peer that probes server/discover and waits for the
                    # answer before initializing must not deadlock; after
                    # the hold timeout flushes, the probe is answered.
                    await client_write.send(
                        SessionMessage(_request(0, "server/discover", {}))
                    )
                    response = await _receive(client_read, 5.0)
                    self.assertEqual(response.message.id, 0)
                    self.assertIsInstance(response.message, mcp_types.JSONRPCError)
                    self.assertEqual(response.message.error.code, METHOD_NOT_FOUND)
                finally:
                    task_group.cancel_scope.cancel()

    async def test_enveloped_probe_without_initialize_is_answered_after_timeout(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams, hold_seconds=0.3
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    # A pure 2026-07-28 probe (no initialize ever) is flushed
                    # after the hold timeout and answered as the modern-era
                    # request it is.
                    await client_write.send(
                        SessionMessage(_enveloped(0, "server/discover"))
                    )
                    response = await _receive(client_read, 5.0)
                    self.assertEqual(response.message.id, 0)
                    self.assertIsInstance(
                        response.message, mcp_types.JSONRPCResponse
                    )
                    self.assertIn("supportedVersions", response.message.result)
                finally:
                    task_group.cancel_scope.cancel()

    async def test_initialize_without_discover_still_works(self):
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            client_read, client_write = client_streams
            konnek, guarded_read, server_write = await self._start_guarded_server(
                server_streams
            )
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    konnek.server.run,
                    guarded_read,
                    server_write,
                    konnek.server.create_initialization_options(),
                )
                try:
                    await client_write.send(
                        SessionMessage(_request(1, "initialize", INITIALIZE_PARAMS))
                    )
                    response = await _receive(client_read, 5.0)
                    self.assertIsInstance(response.message, mcp_types.JSONRPCResponse)
                    self.assertEqual(response.message.id, 1)
                    server_info = response.message.result.get("serverInfo", {})
                    self.assertEqual(server_info.get("name"), "easy-searxng-mcp-server")
                    self.assertNotEqual(server_info.get("version"), "")
                finally:
                    task_group.cancel_scope.cancel()
