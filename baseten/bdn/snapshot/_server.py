"""The hook socket that Baseten's snapshot supervisor calls.

Wire contract, version 1 (HTTP/1.1 over the Unix socket
``SNAPSHOT_SERVER_SOCKET``, one request per connection; the supervisor sends
``Connection: close`` and keeps no pool, so no connection is open when the
container is frozen):

* ``GET /v1/snapshot/ready`` answers ``204`` once the model may be captured. It
  is a barrier, not a one-shot event: a ready request that disconnects leaves it
  in place, and the next one waits for the same condition.
* ``POST /v1/snapshot/pause`` and ``POST /v1/snapshot/resume`` answer ``204``
  once the hook has run, and ``500`` with the error as text when it raised.
* With ``Accept: application/json``, pause and resume answer ``200`` with
  ``{"phases": [...]}``, or ``500`` with ``{"error", "phases"}``. A phase is
  ``{"phase", "start_unix_nano", "end_unix_nano", "outcome", "error_type"?}``.
* An unknown route answers ``404``, and a request that does not parse ``400``.

A container with several engine processes sets ``SNAPSHOT_ENGINE_COUNT``: one
serves ``SNAPSHOT_SERVER_SOCKET``, the others ``<socket>.engine1`` and up, and
the supervisor sends each call to all of them.

Compatibility: headers the server does not know and any request body are
ignored, and a route it does not serve answers ``404``. A later version adds
routes beside these, such as ``/v2/snapshot/pause``, so a caller learns which
versions a server speaks from that ``404``.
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
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, TypeVar

import h11

if sys.platform != "win32":
    import fcntl

logger = logging.getLogger("baseten.bdn.snapshot")

T = TypeVar("T")

READY = ("GET", "/v1/snapshot/ready")
PAUSE = ("POST", "/v1/snapshot/pause")
RESUME = ("POST", "/v1/snapshot/resume")
UNVERSIONED = {
    ("GET", "/snapshot/ready"): READY,
    ("POST", "/snapshot/pause"): PAUSE,
    ("POST", "/snapshot/resume"): RESUME,
}

STARTUP_TARGET_ENV = "SNAPSHOT_STARTUP_TARGET"
STARTUP_TARGET_POLL_SEC = 0.25
# The supervisor's own timeout for one health check.
STARTUP_TARGET_TIMEOUT_SEC = 9.0
# A request line and headers from the supervisor are a few hundred bytes.
MAX_HEADER_BYTES = 16 * 1024
READ_CHUNK_BYTES = 4096
# sun_path holds 108 bytes on Linux, including the terminating NUL.
MAX_SOCKET_PATH_BYTES = 107
PROBE_TIMEOUT_SEC = 1.0
# The number of engine processes in the container, each serving its own hook
# socket; the supervisor calls every one of them.
ENGINE_COUNT_ENV = "SNAPSHOT_ENGINE_COUNT"
# Bounds the wait for another engine process that is choosing its hook socket.
START_LOCK_WAIT_SEC = 15.0
START_LOCK_POLL_SEC = 0.05
_WINDOWS_UNSUPPORTED = "the snapshot hooks need a Unix socket, so Linux or macOS"

_REASONS = {
    200: b"OK",
    204: b"No Content",
    400: b"Bad Request",
    404: b"Not Found",
    500: b"Internal Server Error",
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


class Listener:
    """A bound hook socket and the requests it is answering."""

    def __init__(
        self,
        server: asyncio.Server,
        socket_path: str,
        lock_path: str,
        requests: set[asyncio.Task],
    ) -> None:
        self._server = server
        self._socket_path = socket_path
        self._lock_path = lock_path
        self._requests = requests

    @property
    def socket_path(self) -> str:
        return self._socket_path

    async def close(self) -> None:
        """Removes the socket file, stops accepting and ends the requests in
        progress, such as a ready request still waiting."""
        try:
            # listen() leaves a path alone while its server listens, so under
            # the lock the file is still this listener's until the server stops.
            async with _socket_lock(self._lock_path):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._socket_path)
                self._server.close()
        finally:
            # Also when the lock could not be taken.
            self._server.close()
            for request in list(self._requests):
                request.cancel()
            await asyncio.gather(*self._requests, return_exceptions=True)
            # Until every connection has closed, a loop that stops leaves one
            # whose cleanup then fails when it is garbage collected.
            await self._server.wait_closed()


async def listen(socket_path: str, routes: Mapping[tuple[str, str], Route]) -> Listener:
    """Serves ``routes`` on ``socket_path``, or, when another engine process of
    the container serves it, on the first free ``<socket_path>.engine<N>``
    within ``SNAPSHOT_ENGINE_COUNT``."""
    if sys.platform == "win32":
        raise SnapshotError(_WINDOWS_UNSUPPORTED)
    _check_length(socket_path)
    requests: set[asyncio.Task] = set()

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        request = asyncio.current_task()
        if request is None:
            raise SnapshotError("a hook request runs outside an asyncio task")
        requests.add(request)
        try:
            await _serve(reader, writer, routes)
        finally:
            requests.discard(request)

    # One engine process at a time chooses and binds, or removes, a socket: one
    # that probed a path between another's unlink and bind would unlink that
    # process's socket.
    lock_path = f"{socket_path}.lock"
    async with _socket_lock(lock_path):
        path = await _free_socket_path(socket_path)
        # A socket file nobody listens on was left by a process that exited.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        server = await asyncio.start_unix_server(handle, path)
    return Listener(server, path, lock_path, requests)


@contextlib.asynccontextmanager
async def _socket_lock(lock_path: str) -> AsyncIterator[None]:
    lock = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        await _lock(lock, lock_path)
        yield
    finally:
        os.close(lock)


async def _lock(lock: int, lock_path: str) -> None:
    if sys.platform == "win32":
        raise SnapshotError(_WINDOWS_UNSUPPORTED)
    deadline = time.monotonic() + START_LOCK_WAIT_SEC
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise SnapshotError(
                    f"another process held {lock_path} for {START_LOCK_WAIT_SEC:g}s "
                    "while it chose or removed its hook socket"
                ) from None
            await asyncio.sleep(START_LOCK_POLL_SEC)


async def _free_socket_path(socket_path: str) -> str:
    if not await _accepts_connections(socket_path):
        return socket_path
    count = engine_count()
    if count == 1:
        raise SnapshotError(
            f"{socket_path} is already served. Each engine process in a container "
            f"runs one hook server, and {ENGINE_COUNT_ENV} is 1: set it to the "
            "number of engine processes"
        )
    for number in range(1, count):
        path = f"{socket_path}.engine{number}"
        _check_length(path)
        if not await _accepts_connections(path):
            return path
    raise SnapshotError(
        f"{socket_path} is already served, and so are its engine sockets 1 to "
        f"{count - 1}: {ENGINE_COUNT_ENV}={count} is lower than the number of "
        "engine processes"
    )


def engine_count() -> int:
    """How many engine processes the container runs, each with its own hook
    server: ``SNAPSHOT_ENGINE_COUNT``, 1 when unset."""
    value = os.environ.get(ENGINE_COUNT_ENV, "1")
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise SnapshotError(
            f"{ENGINE_COUNT_ENV} must be a positive integer, got {value!r}"
        )
    return count


def _check_length(socket_path: str) -> None:
    if len(os.fsencode(socket_path)) > MAX_SOCKET_PATH_BYTES:
        raise SnapshotError(
            f"{socket_path} is longer than {MAX_SOCKET_PATH_BYTES} bytes, "
            "the limit of a Unix socket path"
        )


async def _serve(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    routes: Mapping[tuple[str, str], Route],
) -> None:
    connection = h11.Connection(h11.SERVER, max_incomplete_event_size=MAX_HEADER_BYTES)
    try:
        try:
            request = await _read_request(reader, connection)
        except h11.RemoteProtocolError:
            if connection.our_state not in (h11.IDLE, h11.SEND_RESPONSE):
                return
            status, body = 400, "malformed request"
        else:
            if request is None:
                return
            status, body = await _answer(request, routes)
        writer.write(_response(connection, status, body))
        await writer.drain()
    except ConnectionError:
        # The supervisor gave up on this request; a state change stands.
        pass
    finally:
        writer.close()


async def _read_request(
    reader: asyncio.StreamReader, connection: h11.Connection
) -> h11.Request | None:
    """The request, once its body has arrived, or None when the client closed
    before sending one. The body is read and ignored."""
    request = None
    while True:
        event = connection.next_event()
        if event is h11.NEED_DATA:
            connection.receive_data(await reader.read(READ_CHUNK_BYTES))
        elif isinstance(event, h11.Request):
            request = event
        elif isinstance(event, h11.EndOfMessage):
            return request
        elif isinstance(event, h11.ConnectionClosed):
            return None


def _response(
    connection: h11.Connection, status: int, body: str | dict[str, Any]
) -> bytes:
    headers = [("connection", "close")]
    payload = b""
    if status != 204:
        if isinstance(body, dict):
            payload, content_type = json.dumps(body).encode(), "application/json"
        else:
            payload, content_type = body.encode(), "text/plain; charset=utf-8"
        headers += [
            ("content-type", content_type),
            ("content-length", str(len(payload))),
        ]
    events: list[h11.Response | h11.Data | h11.EndOfMessage] = [
        h11.Response(status_code=status, headers=headers, reason=_REASONS[status])
    ]
    if payload:
        events.append(h11.Data(data=payload))
    events.append(h11.EndOfMessage())
    return b"".join(connection.send(event) or b"" for event in events)


async def _answer(
    request: h11.Request, routes: Mapping[tuple[str, str], Route]
) -> tuple[int, str | dict[str, Any]]:
    method = request.method.decode("ascii", "replace")
    path = request.target.decode("ascii", "replace")
    key = UNVERSIONED.get((method, path), (method, path))
    route = routes.get(key)
    if route is None:
        return 404, "not found"
    wants_json = any(
        name == b"accept" and b"application/json" in value.lower()
        for name, value in request.headers
    )
    logger.info("%s %s started", method, path)
    started = time.monotonic()
    phases: list[Phase] | None = [] if wants_json and key != READY else None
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
    """Whether a live server listens on the Unix socket ``path``. A connect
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
