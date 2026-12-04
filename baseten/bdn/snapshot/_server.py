"""The hook server that Baseten's snapshot supervisor calls.

Wire contract (HTTP/1.1 over the Unix socket ``SNAPSHOT_SERVER_SOCKET``, one
request per connection; the supervisor sends ``Connection: close`` and keeps no
pool, so no connection is open when the container is frozen):

* ``GET /snapshot/ready`` answers ``204`` once the model may be captured. It is
  a barrier, not a one-shot event: a ready request that disconnects leaves it in
  place, and the next one waits for the same condition.
* ``POST /snapshot/pause`` and ``POST /snapshot/resume`` answer ``204`` once the
  hook has run, and ``500`` with the error as text when it raised.
* With ``Accept: application/json``, pause and resume answer ``200`` with
  ``{"phases": [...]}``, or ``500`` with ``{"error", "phases"}``. A phase is
  ``{"phase", "start_unix_nano", "end_unix_nano", "outcome", "error_type"?}``.
* Any other route answers ``404``, and a request that does not parse ``400``.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import http.client
import json
import logging
import os
import sys
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar

logger = logging.getLogger("baseten.bdn.snapshot")

T = TypeVar("T")

READY = ("GET", "/snapshot/ready")
PAUSE = ("POST", "/snapshot/pause")
RESUME = ("POST", "/snapshot/resume")

STARTUP_TARGET_ENV = "SNAPSHOT_STARTUP_TARGET"
STARTUP_TARGET_POLL_SEC = 0.25
# The supervisor's own timeout for one health check.
STARTUP_TARGET_TIMEOUT_SEC = 9.0
# A request line and headers from the supervisor are a few hundred bytes.
MAX_HEADER_BYTES = 16 * 1024
# sun_path holds 108 bytes on Linux, including the terminating NUL.
MAX_SOCKET_PATH_BYTES = 107
PROBE_TIMEOUT_SEC = 1.0
_WINDOWS_UNSUPPORTED = "the snapshot hooks need a Unix socket, so Linux or macOS"

_REASONS = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    500: "Internal Server Error",
}

Phase = dict[str, Any]
Route = Callable[[], Awaitable[None]]

_phases: contextvars.ContextVar[list[Phase] | None] = contextvars.ContextVar(
    "baseten_bdn_snapshot_phases", default=None
)


class SnapshotError(Exception):
    """The snapshot hooks cannot be served, or a hook call failed."""


async def run_phase(name: str, step: Awaitable[T]) -> T:
    """Awaits one step of a pause or resume and adds it to the request's
    phases, when the supervisor asked for them."""
    start_unix_nano = time.time_ns()
    try:
        result = await step
    except BaseException as error:
        outcome = "aborted" if isinstance(error, asyncio.CancelledError) else "failed"
        _record(name, start_unix_nano, outcome, type(error).__name__)
        raise
    _record(name, start_unix_nano, "succeeded")
    return result


def _record(
    name: str, start_unix_nano: int, outcome: str, error_type: str | None = None
) -> None:
    phases = _phases.get()
    if phases is None:
        return
    phase: Phase = {
        "phase": name,
        "start_unix_nano": start_unix_nano,
        "end_unix_nano": time.time_ns(),
        "outcome": outcome,
    }
    if error_type is not None:
        phase["error_type"] = error_type
    phases.append(phase)


def startup_target_from_env() -> urllib.parse.SplitResult | None:
    """The model's health URL that the capture waits for. The supervisor allows
    only http://127.0.0.1 and gRPC targets, and a gRPC target is not waited
    for."""
    value = os.environ.get(STARTUP_TARGET_ENV)
    if not value:
        return None
    url = urllib.parse.urlsplit(value)
    if url.scheme != "http" or url.hostname != "127.0.0.1":
        logger.warning(
            "%s=%s is not an http://127.0.0.1 URL; the capture will not wait for it",
            STARTUP_TARGET_ENV,
            value,
        )
        return None
    return url


async def wait_until_healthy(url: urllib.parse.SplitResult) -> None:
    while not await asyncio.to_thread(_healthy, url):
        await asyncio.sleep(STARTUP_TARGET_POLL_SEC)


def _healthy(url: urllib.parse.SplitResult) -> bool:
    """200 to 399 is healthy, as in the supervisor's own check."""
    target = url.path or "/"
    if url.query:
        target += f"?{url.query}"
    connection = http.client.HTTPConnection(
        "127.0.0.1", url.port or 80, timeout=STARTUP_TARGET_TIMEOUT_SEC
    )
    try:
        connection.request("GET", target)
        return 200 <= connection.getresponse().status < 400
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


class HookServer:
    def __init__(self, routes: Mapping[tuple[str, str], Route]) -> None:
        self._routes = dict(routes)

    async def start(self, socket_path: str) -> asyncio.Server:
        if sys.platform == "win32":
            raise SnapshotError(_WINDOWS_UNSUPPORTED)
        if len(os.fsencode(socket_path)) > MAX_SOCKET_PATH_BYTES:
            raise SnapshotError(
                f"{socket_path} is longer than {MAX_SOCKET_PATH_BYTES} bytes, "
                "the limit of a Unix socket path"
            )
        if await _accepts_connections(socket_path):
            raise SnapshotError(
                f"{socket_path} is served by another process: only one process "
                "in the container may call register()"
            )
        # A socket file nobody listens on was left by a process that exited.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(socket_path)
        return await asyncio.start_unix_server(
            self._handle, socket_path, limit=MAX_HEADER_BYTES
        )

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            status, body = await self._answer(reader)
            head = f"HTTP/1.1 {status} {_REASONS[status]}\r\nConnection: close\r\n"
            payload = b""
            if status != 204:
                if isinstance(body, dict):
                    payload, content_type = (
                        json.dumps(body).encode(),
                        "application/json",
                    )
                else:
                    payload, content_type = body.encode(), "text/plain; charset=utf-8"
                head += f"Content-Type: {content_type}\r\nContent-Length: {len(payload)}\r\n"
            writer.write(head.encode() + b"\r\n" + payload)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            # The supervisor gave up on this request; a state change stands.
            pass
        finally:
            writer.close()

    async def _answer(
        self, reader: asyncio.StreamReader
    ) -> tuple[int, str | dict[str, Any]]:
        try:
            request_line = (await reader.readline()).decode("latin-1").split()
            length = 0
            wants_json = False
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                name, _, value = line.decode("latin-1").partition(":")
                name = name.strip().lower()
                if name == "content-length":
                    length = int(value)
                elif name == "accept":
                    wants_json = "application/json" in value.lower()
            if length:
                await reader.readexactly(length)
        except ValueError:
            return 400, "malformed request"
        if len(request_line) != 3:
            return 400, "malformed request"
        method, path, _ = request_line
        route = self._routes.get((method, path))
        if route is None:
            return 404, "not found"
        logger.info("%s %s started", method, path)
        started = time.monotonic()
        phases: list[Phase] | None = (
            [] if wants_json and (method, path) != READY else None
        )
        token = _phases.set(phases)
        try:
            await route()
        except Exception as error:
            logger.exception("%s %s failed", method, path)
            if phases is not None:
                return 500, {"error": str(error), "phases": phases}
            return 500, str(error)
        finally:
            _phases.reset(token)
        logger.info("%s %s done in %.2fs", method, path, time.monotonic() - started)
        if phases is not None:
            return 200, {"phases": phases}
        return 204, ""


async def _accepts_connections(path: str) -> bool:
    """Whether a live process listens on the Unix socket ``path``. A connect
    still pending after PROBE_TIMEOUT_SEC counts: only a live listener with a
    full backlog leaves one pending."""
    if sys.platform == "win32":
        raise SnapshotError(_WINDOWS_UNSUPPORTED)
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(path), PROBE_TIMEOUT_SEC
        )
    except (ConnectionRefusedError, FileNotFoundError):
        return False
    except TimeoutError:
        return True
    writer.close()
    return True
