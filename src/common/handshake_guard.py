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
buffering ALL JSON-RPC *requests* (everything except ``initialize`` itself;
note ``notifications/*`` pass through, they produce no responses) until
``initialize`` has been forwarded, the connection ends, or a short hold
timeout elapses. The initialize response is always written first on the
wire. Requests carrying the 2026-07-28 per-request ``_meta`` envelope are
buffered too: the goose/rmcp client pipelines an *enveloped*
``server/discover`` probe ahead of ``initialize`` and aborts the handshake
when any response reaches the wire first ("conflict initialized response
id: expected 1, got 0"), even a perfectly valid modern-era answer.
Forwarding ``initialize`` first makes the SDK negotiate the legacy era;
the enveloped probe is then answered with an INVALID_REQUEST-style error
AFTER the initialize response, which rmcp tolerates. A peer that never
sends ``initialize`` (a pure 2026-07-28 probe) pays one hold timeout,
after which buffering is disabled and its request is answered as before.

The hold timeout exists for peers that probe ``server/discover`` and wait
for its answer before sending ``initialize``; without it the buffer would
deadlock (probe held, initialize never sent). Two seconds is far above the
sub-millisecond latency of pipelined writes; probe-and-wait peers pay it
once, not per request.
"""

import anyio
from mcp import types as mcp_types

DEFAULT_HOLD_SECONDS = 2.0
"""How long a buffered pre-initialize request may wait for ``initialize``.

Pipelined clients (goose/rmcp) write ``discover`` and ``initialize`` back to
back, so the initialize request arrives within milliseconds; two seconds is
a generous ceiling that only non-pipelining, non-initializing peers ever pay
(and only once per connection, after which buffering is disabled).
"""


_EOF = object()


def _as_request(item):
    """Return the JSONRPCRequest part of a SessionMessage, else None."""
    message = getattr(item, "message", None)
    if isinstance(message, mcp_types.JSONRPCRequest):
        return message
    return None


class PreInitializeRequestBuffer:
    """Read-stream proxy over stdio that forwards ``initialize`` ahead of
    pre-initialize requests.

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
        # Envelope or not: ANY pre-initialize request must not reach the
        # wire before initialize (see the module docstring).
        return True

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
    """Buffer pre-initialize requests on a stdio read stream.

    See the module docstring for the rationale. ``hold_seconds`` controls how
    long a buffered request may wait for ``initialize`` before being flushed.
    """
    return PreInitializeRequestBuffer(stream, hold_seconds)
