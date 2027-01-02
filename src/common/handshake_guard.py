"""Legacy stdio handshake guard for pipeline-happy MCP clients.

Some MCP stdio clients (goose/rmcp, and Warp builds embedding it) send
``server/discover`` (id 0) *before* ``initialize`` (id 1) and pipeline both.
They then dispatch responses in receive order instead of by id, so ANY
response that reaches the wire first makes the client abort the handshake
with ::

    conflict initialized response id: expected 1, got 0

(upstream report: warpdotdev/warp#16960). The MCP Python SDK answers
pre-initialize requests from tasks spawned at read time, while ``initialize``
is handled inline before later messages are dequeued, so pre-initialize
responses race ahead of the initialize response -- deterministically in
practice. Note that even ``server/discover`` itself is answered with a
``-32601`` "Method not found" on legacy-era connections by design: the
monolith validation ladder rejects it at the boundary for the 2024/2025
protocol revisions, before any registered handler runs. Pinning ``mcp`` is
therefore not a viable fix.

This module makes the order deterministic again for the stdio transport by
buffering envelope-free JSON-RPC *requests* (everything except
``initialize`` itself; note ``notifications/*`` pass through, they produce
no responses) until ``initialize`` has been forwarded, the connection ends,
or a short hold timeout elapses. The initialize response is always written
first on a legacy connection. Requests carrying the 2026-07-28 per-request
``_meta`` envelope pass through untouched, so modern peers see no added
latency -- they never carry ``initialize`` and dispatch by id, not receive
order. Once ``initialize`` has been forwarded (or one hold timeout has
elapsed without it), all further requests pass through immediately.

The hold timeout exists for peers that probe ``server/discover`` and wait
for its answer before sending ``initialize``; without it the buffer would
deadlock (probe held, initialize never sent). Two seconds is far above the
sub-millisecond latency of pipelined writes; peers that wait for the probe
pay it once, not per request.
"""

import anyio
from mcp import types as mcp_types

PROTOCOL_VERSION_META = "io.modelcontextprotocol/protocolVersion"
"""Spec-reserved ``_meta`` key that only exists on 2026-07-28 envelopes."""

DEFAULT_HOLD_SECONDS = 2.0
"""How long a buffered pre-initialize request may wait for ``initialize``.

Pipelined clients (goose/rmcp) write ``discover`` and ``initialize`` back to
back, so the initialize request arrives within milliseconds; two seconds is
a generous ceiling that only non-pipelining, non-initializing peers ever pay
(and only once per connection, after which buffering is disabled).
"""


def _meta_of(params):
    """Extract the ``_meta`` mapping from a (possibly validated) params value."""
    if params is None:
        return None
    if isinstance(params, dict):
        return params.get("_meta")
    return getattr(params, "meta", None)  # validated RequestParams (alias '_meta')


def carries_modern_envelope(params) -> bool:
    """Whether the request carries the 2026-07-28 per-request envelope."""
    meta = _meta_of(params)
    try:
        return isinstance(meta, dict) and PROTOCOL_VERSION_META in meta
    except TypeError:  # pragma: no cover - defensive against exotic mapping types
        return False


_EOF = object()


def _as_request(item):
    """Return the JSONRPCRequest part of a SessionMessage, else None."""
    message = getattr(item, "message", None)
    if isinstance(message, mcp_types.JSONRPCRequest):
        return message
    return None


class PreInitializeRequestBuffer:
    """Read-stream proxy over stdio that forwards ``initialize`` ahead of
    envelope-free pre-initialize requests.

    Applied by the stdio transport before the MCP server consumes the read
    stream. Duck-compatible with the SDK's ``ContextReceiveStream``: it
    exposes ``last_context`` (so the dispatcher can restore the sender's
    contextvars), supports ``async for``, ``async with`` and ``aclose()``.
    """

    def __init__(self, inner, hold_seconds: float = DEFAULT_HOLD_SECONDS) -> None:
        self._inner = inner
        self.hold_seconds = max(0.05, float(hold_seconds))
        self._buffer = []
        self._initialize_seen = False
        self._hold = True

    @property
    def last_context(self):
        return getattr(self._inner, "last_context", None)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __aiter__(self):
        return self._reordered()

    async def _read_one(self, iterator):
        try:
            return await anext(iterator)
        except StopAsyncIteration:
            return _EOF

    def _should_buffer(self, item) -> bool:
        if self._initialize_seen or not self._hold:
            return False
        request = _as_request(item)
        if request is None or request.method == "initialize":
            return False
        return not carries_modern_envelope(request.params)

    async def _flush(self):
        buffered, self._buffer = self._buffer, []
        for item in buffered:
            yield item

    async def _reordered(self):
        iterator = self._inner.__aiter__()
        while True:
            if self._buffer:
                with anyio.move_on_after(self.hold_seconds) as scope:
                    item = await self._read_one(iterator)
                if scope.cancelled_caught:
                    # Peer probe-and-waits without initializing; answer what
                    # it sent so it can proceed, then stop holding.
                    self._hold = False
                    async for flushed in self._flush():
                        yield flushed
                    continue
            else:
                item = await self._read_one(iterator)

            if item is _EOF:
                async for flushed in self._flush():
                    yield flushed
                return

            request = _as_request(item)
            if request is not None and request.method == "initialize":
                self._initialize_seen = True
                self._hold = False
                yield item
                async for flushed in self._flush():
                    yield flushed
                continue

            if self._should_buffer(item):
                self._buffer.append(item)
                continue

            if self._buffer:
                async for flushed in self._flush():
                    yield flushed
            yield item

    async def __aenter__(self) -> "PreInitializeRequestBuffer":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        await self.aclose()
        return False

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


def buffer_pre_initialize_requests(stream, hold_seconds: float = DEFAULT_HOLD_SECONDS):
    """Buffer envelope-free pre-initialize requests on a stdio read stream.

    See the module docstring for the rationale. ``hold_seconds`` controls how
    long a buffered request may wait for ``initialize`` before being flushed.
    """
    return PreInitializeRequestBuffer(stream, hold_seconds)
