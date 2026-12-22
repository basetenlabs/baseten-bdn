from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Iterator

import pytest

from baseten.bdn import snapshot
from baseten.bdn.snapshot import _server

unix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the hook server listens on a Unix socket"
)


@pytest.fixture
def socket_path(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # Short, because macOS holds 104 bytes in a Unix socket path.
    directory = tempfile.mkdtemp(prefix="bdn-snap-", dir="/tmp")
    path = os.path.join(directory, "hooks.sock")
    monkeypatch.setenv("SNAPSHOT_SERVER_SOCKET", path)
    monkeypatch.delenv("SNAPSHOT_STARTUP_TARGET", raising=False)
    yield path
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def no_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SNAPSHOT_SERVER_SOCKET", raising=False)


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


def send(path: str, request: bytes, timeout_sec: float = 5.0) -> tuple[int, bytes]:
    with unix_socket() as client:
        client.settimeout(timeout_sec)
        client.connect(path)
        client.sendall(request)
        response = b""
        while chunk := client.recv(65536):
            response += chunk
    if not response:
        raise ConnectionResetError("the hook server closed without an answer")
    head, _, body = response.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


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
    request = f"{method} {route} HTTP/1.1\r\n{headers}\r\n".encode()
    return send(path, request, timeout_sec)


@pytest.mark.usefixtures("no_socket")
def test_without_a_socket_the_server_serves_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="baseten.bdn.snapshot")
    recorder = Recorder()

    with snapshot.HookServer(
        pause=recorder.pause, resume=recorder.resume, hold_capture=True
    ) as hooks:
        hooks.ready_for_capture()

    assert "SNAPSHOT_SERVER_SOCKET is not set" in caplog.text


@pytest.mark.usefixtures("no_socket")
def test_a_server_starts_once() -> None:
    recorder = Recorder()
    hooks = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
    hooks.start()
    with pytest.raises(snapshot.SnapshotError, match="already started"):
        hooks.start()


def test_a_relative_socket_path_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNAPSHOT_SERVER_SOCKET", "hooks.sock")
    recorder = Recorder()
    hooks = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
    with pytest.raises(snapshot.SnapshotError, match="absolute path"):
        hooks.start()


def test_ready_for_capture_needs_hold_capture() -> None:
    recorder = Recorder()
    hooks = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
    with pytest.raises(snapshot.SnapshotError, match="hold_capture=True"):
        hooks.ready_for_capture()


def test_hook_server_refuses_async_hooks() -> None:
    async def pause() -> None:
        pass

    recorder = Recorder()
    with pytest.raises(TypeError, match="AsyncHookServer"):
        snapshot.HookServer(pause=pause, resume=recorder.resume)


@unix_only
def test_pause_and_resume_each_run_once(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204
        assert recorder.calls == ["pause"]
        assert call(socket_path, "POST", "/v1/snapshot/resume")[0] == 204
        assert call(socket_path, "POST", "/v1/snapshot/resume")[0] == 204
    assert recorder.calls == ["pause", "resume"]


@unix_only
def test_resume_without_pause_skips_the_hook(socket_path: str) -> None:
    # Another replica took the capture, so the supervisor resumes this one
    # without pausing it.
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "POST", "/v1/snapshot/resume")[0] == 204
        status, body = call(socket_path, "POST", "/v1/snapshot/pause")

    assert recorder.calls == []
    assert status == 500
    assert b"pause after resume" in body


@unix_only
def test_pause_reports_its_phase(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        status, body = call(socket_path, "POST", "/v1/snapshot/pause", accept_json=True)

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
    with snapshot.HookServer(pause=pause, resume=recorder.resume):
        status, body = call(socket_path, "POST", "/v1/snapshot/pause", accept_json=True)
        assert status == 500
        answer = json.loads(body)
        assert "out of memory" in answer["error"]
        [phase] = answer["phases"]
        assert phase["outcome"] == "failed"
        assert phase["error_type"] == "RuntimeError"

        for route in ("/v1/snapshot/pause", "/v1/snapshot/resume"):
            status, body = call(socket_path, "POST", route)
            assert status == 500
            assert b"an earlier hook failed" in body
    assert attempts == ["pause"]
    assert recorder.calls == []


@unix_only
def test_a_plain_hook_that_returns_an_awaitable_fails(socket_path: str) -> None:
    async def sleep() -> None:
        pass

    recorder = Recorder()
    with snapshot.HookServer(pause=lambda: sleep(), resume=recorder.resume):
        status, body = call(socket_path, "POST", "/v1/snapshot/pause")

    assert status == 500
    assert b"returned an awaitable" in body


@unix_only
async def test_async_hooks_run_on_the_servers_loop(socket_path: str) -> None:
    loops = []

    async def pause() -> None:
        loops.append(asyncio.get_running_loop())

    async def resume() -> None:
        loops.append(asyncio.get_running_loop())

    async with snapshot.AsyncHookServer(pause=pause, resume=resume):
        for route in ("/v1/snapshot/pause", "/v1/snapshot/resume"):
            status, _ = await asyncio.to_thread(call, socket_path, "POST", route)
            assert status == 204

    assert loops == [asyncio.get_running_loop()] * 2


@unix_only
async def test_an_async_hook_that_returns_no_awaitable_fails(socket_path: str) -> None:
    # Deliberately wrong: plain functions where AsyncHookServer wants awaitables.
    recorder = Recorder()
    hooks = snapshot.AsyncHookServer(
        pause=recorder.pause,  # ty: ignore[invalid-argument-type]
        resume=recorder.resume,  # ty: ignore[invalid-argument-type]
    )
    async with hooks:
        status, body = await asyncio.to_thread(
            call, socket_path, "POST", "/v1/snapshot/pause"
        )

    assert status == 500
    assert b"not an awaitable" in body


@unix_only
async def test_async_hold_capture_holds_ready(socket_path: str) -> None:
    async def noop() -> None:
        pass

    async with snapshot.AsyncHookServer(
        pause=noop, resume=noop, hold_capture=True
    ) as hooks:
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(
                call, socket_path, "GET", "/v1/snapshot/ready", timeout_sec=0.3
            )
        hooks.ready_for_capture()
        status, _ = await asyncio.to_thread(
            call, socket_path, "GET", "/v1/snapshot/ready"
        )

    assert status == 204


async def noop() -> None:
    pass


async def post(socket_path: str, route: str) -> tuple[int, bytes]:
    return await asyncio.to_thread(call, socket_path, "POST", route)


async def ready(socket_path: str) -> tuple[int, bytes]:
    return await asyncio.to_thread(call, socket_path, "GET", "/v1/snapshot/ready")


async def assert_waits(task: asyncio.Task[None]) -> None:
    await asyncio.sleep(0.2)
    assert not task.done()


@pytest.mark.usefixtures("no_socket")
async def test_serving_returns_at_once_without_a_socket() -> None:
    async with snapshot.AsyncHookServer(pause=noop, resume=noop) as hooks:
        await asyncio.wait_for(hooks.serving(), 1)


async def test_serving_needs_start() -> None:
    with pytest.raises(snapshot.SnapshotError, match="before start"):
        await snapshot.AsyncHookServer(pause=noop, resume=noop).serving()


@unix_only
async def test_serving_waits_for_the_resume_after_a_capture(socket_path: str) -> None:
    calls = []

    async def pause() -> None:
        calls.append("pause")

    async def resume() -> None:
        calls.append("resume")

    async with snapshot.AsyncHookServer(
        pause=pause, resume=resume, hold_capture=True
    ) as hooks:
        serving = asyncio.create_task(hooks.serving())
        hooks.ready_for_capture()
        assert (await ready(socket_path))[0] == 204
        assert (await post(socket_path, "/v1/snapshot/pause"))[0] == 204
        await assert_waits(serving)
        assert (await post(socket_path, "/v1/snapshot/resume"))[0] == 204
        await asyncio.wait_for(serving, 5)

    assert calls == ["pause", "resume"]


@unix_only
async def test_serving_returns_when_another_replica_takes_the_capture(
    socket_path: str,
) -> None:
    # The supervisor resumes this replica without pausing it, so the resume
    # hook is skipped, and serving() still returns.
    async with snapshot.AsyncHookServer(
        pause=noop, resume=noop, hold_capture=True
    ) as hooks:
        serving = asyncio.create_task(hooks.serving())
        hooks.ready_for_capture()
        assert (await ready(socket_path))[0] == 204
        await assert_waits(serving)
        assert (await post(socket_path, "/v1/snapshot/resume"))[0] == 204
        await asyncio.wait_for(serving, 5)


@unix_only
async def test_serving_after_the_ready_deadline_refuses_a_later_capture(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNAPSHOT_READY_TIMEOUT_SECS", "0")
    async with snapshot.AsyncHookServer(
        pause=noop, resume=noop, hold_capture=True
    ) as hooks:
        await asyncio.wait_for(hooks.serving(), 5)
        hooks.ready_for_capture()
        status, body = await ready(socket_path)
        assert status == 500
        assert b"ready deadline passed" in body
        status, body = await post(socket_path, "/v1/snapshot/pause")

    assert status == 500
    assert b"pause after resume" in body


@unix_only
async def test_serving_after_the_ready_deadline_does_not_wait_for_a_pause_after_ready(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A supervisor that gave up before ready was answered never sends a pause.
    monkeypatch.setenv("SNAPSHOT_READY_TIMEOUT_SECS", "0")
    async with snapshot.AsyncHookServer(pause=noop, resume=noop) as hooks:
        assert (await ready(socket_path))[0] == 204
        await asyncio.wait_for(hooks.serving(), 5)
        status, body = await post(socket_path, "/v1/snapshot/pause")

    assert status == 500
    assert b"pause after resume" in body


@unix_only
async def test_serving_past_the_ready_deadline_waits_for_a_capture_under_way(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNAPSHOT_READY_TIMEOUT_SECS", "0")
    async with snapshot.AsyncHookServer(pause=noop, resume=noop) as hooks:
        assert (await ready(socket_path))[0] == 204
        assert (await post(socket_path, "/v1/snapshot/pause"))[0] == 204
        serving = asyncio.create_task(hooks.serving())
        await assert_waits(serving)
        assert (await post(socket_path, "/v1/snapshot/resume"))[0] == 204
        await asyncio.wait_for(serving, 5)


@unix_only
async def test_serving_raises_after_a_failed_hook(socket_path: str) -> None:
    async def pause() -> None:
        raise RuntimeError("no memory to free")

    async with snapshot.AsyncHookServer(pause=pause, resume=noop) as hooks:
        serving = asyncio.create_task(hooks.serving())
        assert (await post(socket_path, "/v1/snapshot/pause"))[0] == 500
        with pytest.raises(snapshot.SnapshotError, match="pause raised"):
            await asyncio.wait_for(serving, 5)


@unix_only
def test_a_second_server_on_the_socket_fails(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        second = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
        with pytest.raises(snapshot.SnapshotError, match="already served"):
            second.start()
        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204


@unix_only
def test_a_socket_another_process_serves_is_left_alone(socket_path: str) -> None:
    recorder = Recorder()
    hooks = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
    with unix_socket() as listener:
        listener.bind(socket_path)
        listener.listen()
        with pytest.raises(snapshot.SnapshotError, match="already served"):
            hooks.start()
        assert os.path.exists(socket_path)


@unix_only
def test_each_engine_process_serves_its_own_socket(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNAPSHOT_ENGINE_COUNT", "3")
    engines = [Recorder() for _ in range(3)]
    with contextlib.ExitStack() as stack:
        for engine in engines:
            stack.enter_context(
                snapshot.HookServer(pause=engine.pause, resume=engine.resume)
            )
        fourth = snapshot.HookServer(pause=engines[0].pause, resume=engines[0].resume)
        with pytest.raises(snapshot.SnapshotError, match="SNAPSHOT_ENGINE_COUNT=3"):
            fourth.start()

        assert call(f"{socket_path}.engine2", "POST", "/v1/snapshot/pause")[0] == 204
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204

        assert [engine.calls for engine in engines] == [["pause"], [], ["pause"]]
    assert not os.path.exists(f"{socket_path}.engine1")


@unix_only
def test_engine_processes_that_start_together_take_different_sockets(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNAPSHOT_ENGINE_COUNT", "4")
    engines = [Recorder() for _ in range(4)]
    servers = [
        snapshot.HookServer(pause=engine.pause, resume=engine.resume)
        for engine in engines
    ]
    threads = [threading.Thread(target=server.start) for server in servers]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        paths = [socket_path] + [f"{socket_path}.engine{n}" for n in range(1, 4)]
        for path in paths:
            assert call(path, "POST", "/v1/snapshot/pause")[0] == 204

        assert [engine.calls for engine in engines] == [["pause"]] * 4
    finally:
        for server in servers:
            server.close()


@unix_only
def test_an_engine_socket_left_by_an_exited_process_is_replaced(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNAPSHOT_ENGINE_COUNT", "2")
    with unix_socket() as stale:
        stale.bind(f"{socket_path}.engine1")
    first, second = Recorder(), Recorder()
    with (
        snapshot.HookServer(pause=first.pause, resume=first.resume),
        snapshot.HookServer(pause=second.pause, resume=second.resume),
    ):
        assert call(f"{socket_path}.engine1", "POST", "/v1/snapshot/pause")[0] == 204
        assert second.calls == ["pause"]


@unix_only
@pytest.mark.parametrize("value", ["0", "two"])
def test_an_engine_count_that_is_not_a_positive_integer_fails(
    socket_path: str, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SNAPSHOT_ENGINE_COUNT", value)
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        second = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
        with pytest.raises(snapshot.SnapshotError, match="positive integer"):
            second.start()


@unix_only
def test_a_start_lock_held_too_long_fails(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform == "win32":
        pytest.skip("needs flock")
    import fcntl

    from baseten.bdn.snapshot import _server

    monkeypatch.setattr(_server, "START_LOCK_WAIT_SEC", 0.2)
    recorder = Recorder()
    hooks = snapshot.HookServer(pause=recorder.pause, resume=recorder.resume)
    with open(f"{socket_path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(snapshot.SnapshotError, match="held"):
            hooks.start()
    assert not os.path.exists(socket_path)


@unix_only
def test_a_socket_file_left_by_an_exited_process_is_replaced(socket_path: str) -> None:
    with unix_socket() as stale:
        stale.bind(socket_path)
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204


@unix_only
def test_hold_capture_holds_ready_until_ready_for_capture(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(
        pause=recorder.pause, resume=recorder.resume, hold_capture=True
    ) as hooks:
        # A ready request that gives up leaves the barrier in place.
        with pytest.raises(TimeoutError):
            call(socket_path, "GET", "/v1/snapshot/ready", timeout_sec=0.3)
        hooks.ready_for_capture()

        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204


@unix_only
def test_close_ends_a_waiting_ready_request_and_removes_the_socket(
    socket_path: str,
) -> None:
    recorder = Recorder()
    hooks = snapshot.HookServer(
        pause=recorder.pause, resume=recorder.resume, hold_capture=True
    )
    hooks.start()
    errors: list[BaseException] = []

    def ready() -> None:
        try:
            call(socket_path, "GET", "/v1/snapshot/ready", timeout_sec=10)
        except OSError as error:
            errors.append(error)

    waiter = threading.Thread(target=ready)
    waiter.start()
    time.sleep(0.2)
    hooks.close()
    waiter.join(5)

    assert [type(error) for error in errors] == [ConnectionResetError]
    assert not os.path.exists(socket_path)
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204


@unix_only
async def test_close_leaves_a_socket_another_engine_bound_while_it_closed(
    socket_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    closing = await _server.listen(socket_path, {})
    wait_closed = closing._server.wait_closed
    started: list[_server.Listener] = []

    async def start_another_engine() -> None:
        await wait_closed()
        started.append(await _server.listen(socket_path, {}))

    monkeypatch.setattr(closing._server, "wait_closed", start_another_engine)
    await closing.close()

    assert started[0].socket_path == socket_path
    assert os.path.exists(socket_path)
    await started[0].close()
    assert not os.path.exists(socket_path)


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
        with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
            with pytest.raises(TimeoutError):
                call(socket_path, "GET", "/v1/snapshot/ready", timeout_sec=0.6)
            healthy.set()

            assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204
    finally:
        server.shutdown()
        server.server_close()


@unix_only
def test_an_unknown_route_is_not_found(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "POST", "/v1/snapshot/ready")[0] == 404
        assert call(socket_path, "POST", "/v2/snapshot/pause")[0] == 404
        assert call(socket_path, "POST", "/snapshot/ready")[0] == 404

    assert recorder.calls == []


@unix_only
def test_the_routes_without_v1_run_the_same_hooks(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        assert call(socket_path, "GET", "/snapshot/ready", accept_json=True)[0] == 204
        status, body = call(socket_path, "POST", "/snapshot/pause", accept_json=True)
        assert status == 200
        assert [phase["phase"] for phase in json.loads(body)["phases"]] == ["pause"]
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204
        assert call(socket_path, "POST", "/snapshot/resume")[0] == 204

    assert recorder.calls == ["pause", "resume"]


def fork() -> int:
    if sys.platform == "win32":
        pytest.skip("needs os.fork")
    return os.fork()


def wait_for_child(pid: int) -> int:
    """The forked child's exit code; fails the test if it has not exited in 5 s."""
    if sys.platform == "win32":
        pytest.skip("needs os.fork")
    deadline = time.monotonic() + 5
    while True:
        waited, status = os.waitpid(pid, os.WNOHANG)
        if waited:
            return os.waitstatus_to_exitcode(status)
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("close() in the forked child did not return")
        time.sleep(0.01)


@unix_only
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_close_in_a_forked_child_leaves_the_parents_server(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume) as hooks:
        pid = fork()
        if pid == 0:
            code = 1
            try:
                hooks.close()
                code = 0
            finally:
                os._exit(code)
        assert wait_for_child(pid) == 0
        assert call(socket_path, "GET", "/v1/snapshot/ready")[0] == 204


@unix_only
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
async def test_async_close_in_a_forked_child_leaves_the_parents_socket(
    socket_path: str,
) -> None:
    async def hook() -> None:
        pass

    async with snapshot.AsyncHookServer(pause=hook, resume=hook) as hooks:
        pid = fork()
        if pid == 0:
            code = 1
            try:
                # The child has no running loop of its own, so it drives close() by hand.
                with contextlib.suppress(StopIteration):
                    hooks.close().send(None)
                code = 0
            finally:
                os._exit(code)
        assert wait_for_child(pid) == 0
        status, _ = await asyncio.to_thread(
            call, socket_path, "GET", "/v1/snapshot/ready"
        )
        assert status == 204


@unix_only
def test_a_malformed_request_is_refused(socket_path: str) -> None:
    recorder = Recorder()
    with snapshot.HookServer(pause=recorder.pause, resume=recorder.resume):
        status, _ = send(socket_path, b"NOT HTTP AT ALL\r\n\r\n")

    assert status == 400
    assert recorder.calls == []


@unix_only
@pytest.mark.parametrize("timeout_env, expected", [("30", 30), (None, 60), ("x", 60)])
def test_pause_time_left_counts_down_from_the_hook_timeout(
    socket_path: str,
    monkeypatch: pytest.MonkeyPatch,
    timeout_env: str | None,
    expected: int,
) -> None:
    if timeout_env is None:
        monkeypatch.delenv("SNAPSHOT_HOOK_TIMEOUT_SECS", raising=False)
    else:
        monkeypatch.setenv("SNAPSHOT_HOOK_TIMEOUT_SECS", timeout_env)
    seen: list[float] = []

    def pause() -> None:
        # HookServer runs this in its worker thread.
        seen.append(snapshot.pause_time_left())

    with snapshot.HookServer(pause=pause, resume=lambda: None):
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204

    [left] = seen
    assert expected - 5 < left <= expected


@unix_only
def test_pause_time_left_outside_a_pause_raises(socket_path: str) -> None:
    errors: list[str] = []

    def resume() -> None:
        try:
            snapshot.pause_time_left()
        except snapshot.SnapshotError as error:
            errors.append(str(error))

    with pytest.raises(snapshot.SnapshotError, match="outside a pause"):
        snapshot.pause_time_left()
    with snapshot.HookServer(pause=lambda: None, resume=resume):
        assert call(socket_path, "POST", "/v1/snapshot/pause")[0] == 204
        assert call(socket_path, "POST", "/v1/snapshot/resume")[0] == 204

    assert errors == ["pause_time_left() is called outside a pause"]


PLATFORM_PIPE = "/run/snapshot-mps/pipe"


def test_leave_mps_hides_the_platform_daemon_until_mps_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", PLATFORM_PIPE)
    monkeypatch.delenv("SNAPSHOT_MPS_PIPE_DIRECTORY", raising=False)

    snapshot.leave_mps()
    assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ
    with snapshot.mps_client():
        assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == PLATFORM_PIPE
    assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ


@pytest.mark.parametrize("pipe_directory", ["/tmp/own-mps", None])
def test_leave_mps_leaves_any_other_mps_alone(
    monkeypatch: pytest.MonkeyPatch, pipe_directory: str | None
) -> None:
    if pipe_directory is None:
        monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    else:
        monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", pipe_directory)
    monkeypatch.delenv("SNAPSHOT_MPS_PIPE_DIRECTORY", raising=False)

    snapshot.leave_mps()
    with snapshot.mps_client():
        assert os.environ.get("CUDA_MPS_PIPE_DIRECTORY") == pipe_directory
    assert os.environ.get("CUDA_MPS_PIPE_DIRECTORY") == pipe_directory
