from __future__ import annotations

import asyncio
import http.server
import json
import logging
import os
import shutil
import socket
import sys
import tempfile
import threading
from collections.abc import Iterator

import pytest

from baseten.bdn import snapshot
from baseten.bdn.snapshot import _registration

unix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the hook server listens on a Unix socket"
)


@pytest.fixture(autouse=True)
def forget_registration() -> Iterator[None]:
    yield
    current = _registration._current
    if current is not None:
        current._close()


@pytest.fixture
def socket_path(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # Short, because macOS holds 104 bytes in a Unix socket path.
    directory = tempfile.mkdtemp(prefix="bdn-snap-", dir="/tmp")
    path = os.path.join(directory, "hooks.sock")
    monkeypatch.setenv("SNAPSHOT_SERVER_SOCKET", path)
    monkeypatch.delenv("SNAPSHOT_STARTUP_TARGET", raising=False)
    yield path
    shutil.rmtree(directory, ignore_errors=True)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def pause(self) -> None:
        self.calls.append("pause")

    def resume(self) -> None:
        self.calls.append("resume")


def unix_socket() -> socket.socket:
    if sys.platform == "win32":
        pytest.skip("the hook server listens on a Unix socket")
    return socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)


def call(
    path: str,
    method: str,
    route: str,
    *,
    accept_json: bool = False,
    timeout_sec: float = 5.0,
) -> tuple[int, bytes]:
    """One request, sent the way the supervisor sends it."""
    headers = "Host: localhost\r\nConnection: close\r\nContent-Length: 0\r\n"
    if accept_json:
        headers += "Accept: application/json\r\n"
    with unix_socket() as client:
        client.settimeout(timeout_sec)
        client.connect(path)
        client.sendall(f"{method} {route} HTTP/1.1\r\n{headers}\r\n".encode())
        response = b""
        while chunk := client.recv(65536):
            response += chunk
    head, _, body = response.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


def test_without_a_socket_register_serves_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SNAPSHOT_SERVER_SOCKET", raising=False)
    caplog.set_level(logging.INFO, logger="baseten.bdn.snapshot")
    recorder = Recorder()

    registration = snapshot.register(
        pause=recorder.pause, resume=recorder.resume, hold_capture=True
    )
    registration.ready_for_capture()

    assert "GPU snapshots are off for this container" in caplog.text
    with pytest.raises(snapshot.SnapshotError, match="already called"):
        snapshot.register(pause=recorder.pause, resume=recorder.resume)


def test_a_relative_socket_path_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNAPSHOT_SERVER_SOCKET", "hooks.sock")
    recorder = Recorder()
    with pytest.raises(snapshot.SnapshotError, match="absolute path"):
        snapshot.register(pause=recorder.pause, resume=recorder.resume)


def test_ready_for_capture_needs_hold_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SNAPSHOT_SERVER_SOCKET", raising=False)
    recorder = Recorder()
    registration = snapshot.register(pause=recorder.pause, resume=recorder.resume)
    with pytest.raises(snapshot.SnapshotError, match="hold_capture=True"):
        registration.ready_for_capture()


@unix_only
def test_pause_and_resume_each_run_once(socket_path: str) -> None:
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)

    assert call(socket_path, "GET", "/snapshot/ready")[0] == 204
    assert call(socket_path, "POST", "/snapshot/pause")[0] == 204
    assert call(socket_path, "POST", "/snapshot/pause")[0] == 204
    assert recorder.calls == ["pause"]
    assert call(socket_path, "POST", "/snapshot/resume")[0] == 204
    assert call(socket_path, "POST", "/snapshot/resume")[0] == 204
    assert recorder.calls == ["pause", "resume"]


@unix_only
def test_resume_without_pause_skips_the_hook(socket_path: str) -> None:
    # Another replica took the capture, so the supervisor resumes this one
    # without pausing it.
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)

    assert call(socket_path, "POST", "/snapshot/resume")[0] == 204
    status, body = call(socket_path, "POST", "/snapshot/pause")

    assert recorder.calls == []
    assert status == 500
    assert b"pause after resume" in body


@unix_only
def test_pause_reports_its_phase(socket_path: str) -> None:
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)

    status, body = call(socket_path, "POST", "/snapshot/pause", accept_json=True)

    assert status == 200
    [phase] = json.loads(body)["phases"]
    assert phase["phase"] == "pause"
    assert phase["outcome"] == "succeeded"
    assert phase["start_unix_nano"] <= phase["end_unix_nano"]


@unix_only
def test_a_failed_hook_fails_every_later_call(socket_path: str) -> None:
    attempts = []

    def pause() -> None:
        attempts.append("pause")
        raise RuntimeError("out of memory")

    recorder = Recorder()
    snapshot.register(pause=pause, resume=recorder.resume)

    status, body = call(socket_path, "POST", "/snapshot/pause", accept_json=True)
    assert status == 500
    answer = json.loads(body)
    assert "out of memory" in answer["error"]
    [phase] = answer["phases"]
    assert phase["outcome"] == "failed"
    assert phase["error_type"] == "RuntimeError"

    for route in ("/snapshot/pause", "/snapshot/resume"):
        status, body = call(socket_path, "POST", route)
        assert status == 500
        assert b"an earlier hook failed" in body
    assert attempts == ["pause"]
    assert recorder.calls == []


@unix_only
def test_a_hook_that_returns_an_awaitable_fails(socket_path: str) -> None:
    async def sleep() -> None:
        pass

    recorder = Recorder()
    snapshot.register(pause=lambda: sleep(), resume=recorder.resume)

    status, body = call(socket_path, "POST", "/snapshot/pause")

    assert status == 500
    assert b"returned an awaitable" in body


@unix_only
async def test_async_hooks_run_on_the_loop_that_registered(socket_path: str) -> None:
    loops = []

    async def pause() -> None:
        loops.append(asyncio.get_running_loop())

    recorder = Recorder()
    snapshot.register(pause=pause, resume=recorder.resume)

    status, _ = await asyncio.to_thread(call, socket_path, "POST", "/snapshot/pause")

    assert status == 204
    assert loops == [asyncio.get_running_loop()]


@unix_only
def test_async_hooks_registered_outside_a_loop_run_on_the_sdk_thread(
    socket_path: str,
) -> None:
    threads = []

    async def pause() -> None:
        threads.append(threading.current_thread().name)

    recorder = Recorder()
    snapshot.register(pause=pause, resume=recorder.resume)

    assert call(socket_path, "POST", "/snapshot/pause")[0] == 204
    assert threads == ["baseten-bdn-snapshot"]


@unix_only
def test_a_second_register_fails(socket_path: str) -> None:
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)
    with pytest.raises(snapshot.SnapshotError, match="already called"):
        snapshot.register(pause=recorder.pause, resume=recorder.resume)


@unix_only
def test_a_socket_another_process_serves_is_left_alone(socket_path: str) -> None:
    recorder = Recorder()
    with unix_socket() as listener:
        listener.bind(socket_path)
        listener.listen()
        with pytest.raises(snapshot.SnapshotError, match="served by another process"):
            snapshot.register(pause=recorder.pause, resume=recorder.resume)
        assert os.path.exists(socket_path)


@unix_only
def test_a_socket_file_left_by_an_exited_process_is_replaced(socket_path: str) -> None:
    with unix_socket() as stale:
        stale.bind(socket_path)
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)

    assert call(socket_path, "GET", "/snapshot/ready")[0] == 204


@unix_only
def test_hold_capture_holds_ready_until_ready_for_capture(socket_path: str) -> None:
    recorder = Recorder()
    registration = snapshot.register(
        pause=recorder.pause, resume=recorder.resume, hold_capture=True
    )

    # A ready request that gives up leaves the barrier in place.
    with pytest.raises(TimeoutError):
        call(socket_path, "GET", "/snapshot/ready", timeout_sec=0.3)
    registration.ready_for_capture()

    assert call(socket_path, "GET", "/snapshot/ready")[0] == 204


@unix_only
def test_ready_waits_for_the_startup_target(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    healthy = threading.Event()

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if healthy.is_set() else 503)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv(
            "SNAPSHOT_STARTUP_TARGET",
            f"http://127.0.0.1:{server.server_port}/v1/models/model",
        )
        recorder = Recorder()
        snapshot.register(pause=recorder.pause, resume=recorder.resume)

        with pytest.raises(TimeoutError):
            call(socket_path, "GET", "/snapshot/ready", timeout_sec=0.6)
        healthy.set()

        assert call(socket_path, "GET", "/snapshot/ready")[0] == 204
    finally:
        server.shutdown()
        server.server_close()


@unix_only
def test_an_unknown_route_is_not_found(socket_path: str) -> None:
    recorder = Recorder()
    snapshot.register(pause=recorder.pause, resume=recorder.resume)

    assert call(socket_path, "POST", "/snapshot/ready")[0] == 404
