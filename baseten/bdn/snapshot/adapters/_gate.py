from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# What a turned-away client is told to wait: a pause takes seconds to a minute.
RETRY_AFTER_SEC = 1
_REFUSAL = json.dumps({"error": "the server is pausing for a snapshot, retry"}).encode()


class AdmissionGate:
    """Closed while pause waits for the running requests. ``count`` is the
    requests it let through that have not finished."""

    def __init__(self) -> None:
        self.closed = False
        self.count = 0


class GateMiddleware:
    """Answers new inference requests with 503 while the gate is closed.

    Pure ASGI, so a streaming response is not buffered and a client that
    disconnects still unwinds through ``finally``. POST and PUT requests and
    WebSocket sessions are gated, and health checks, metrics and lifespan
    events pass untouched. vLLM serves realtime inference over WebSocket,
    so a session counts for its whole lifetime."""

    GATED_METHODS = ("POST", "PUT")

    def __init__(self, app: ASGIApp, gate: AdmissionGate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        websocket = scope["type"] == "websocket"
        if not websocket and (
            scope["type"] != "http" or scope["method"] not in self.GATED_METHODS
        ):
            await self.app(scope, receive, send)
            return
        # No await between the check and the increment: pause reads the count
        # after it closes the gate, so a request is either refused or counted.
        if self.gate.closed:
            await _refuse(scope, receive, send, websocket)
            return
        self.gate.count += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.gate.count -= 1


async def _refuse(scope: Scope, receive: Receive, send: Send, websocket: bool) -> None:
    prefix = "http.response"
    if websocket:
        await receive()
        if "websocket.http.response" not in scope.get("extensions", {}):
            # Without the denial extension the server turns this close into a 403.
            await send({"type": "websocket.close", "code": 1013})
            return
        prefix = "websocket.http.response"
    await send(
        {
            "type": f"{prefix}.start",
            "status": 503,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(_REFUSAL)).encode()),
                (b"retry-after", str(RETRY_AFTER_SEC).encode()),
            ],
        }
    )
    await send({"type": f"{prefix}.body", "body": _REFUSAL})
