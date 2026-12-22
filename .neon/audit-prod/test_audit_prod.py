from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload import (
    AsyncHotLoadClient,
    HotLoadAPIError,
    HotLoadClient,
    HotLoadCommitTimeoutError,
    HotLoadConnectionError,
    HotLoadError,
    HotLoadTimeoutError,
    SharedVolume,
)

SOURCE = "bdn:cache/kernels:v1"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
READ_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8GTM"
COMMITTED_DIGEST = "b3:" + "a" * 64

WRITABLE_ATTACHMENT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}

READ_ATTACHMENT: dict[str, Any] = {
    "id": READ_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "pinned_source": "bdn:cache/kernels@b3:" + "1" * 64,
    "state": "READY",
}


def write_block(state: str, **fields: Any) -> dict[str, Any]:
    return {
        "state": state,
        "files_open_for_write": 0,
        "bytes_written": "4096",
        "bytes_dirty": "0",
        "bytes_staged": "0",
        "bytes_uploaded": "4096",
        "upload_rate_bytes_per_sec": "0",
        **fields,
    }


COMMITTING = write_block("committing")
COMMITTED_V1 = write_block(
    "committed",
    committed={"digest": COMMITTED_DIGEST, "sequence": "1", "tags": ["v1"]},
)


class _ThreadingUnixHTTPServer(
    socketserver.ThreadingMixIn, socketserver.UnixStreamServer
):
    daemon_threads = True
    allow_reuse_address = True


def _start_uds_server(
    sock_path: Path, handler_cls: type[http.server.BaseHTTPRequestHandler]
) -> tuple[_ThreadingUnixHTTPServer, threading.Thread]:
    if sock_path.exists():
        sock_path.unlink()
    server = _ThreadingUnixHTTPServer(str(sock_path), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_uds_server(
    server: _ThreadingUnixHTTPServer, thread: threading.Thread
) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)


# 1. Final poll at commit deadline gets 1ms socket timeout on real Unix socket
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_final_poll_1ms_timeout_fails_on_real_unix_socket(
    asynchronous: bool, tmp_path: Path
) -> None:
    sock_path = tmp_path / "hl_final.sock"
    polls = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self._send_json(202, COMMITTING)

        def do_GET(self) -> None:
            nonlocal polls
            polls += 1
            if polls == 1:
                self._send_json(200, {**WRITABLE_ATTACHMENT, "write": COMMITTING})
            else:
                # Realistic 10ms mount status query at final poll
                time.sleep(0.01)
                self._send_json(200, {**WRITABLE_ATTACHMENT, "write": COMMITTED_V1})

    server, thread = _start_uds_server(sock_path, Handler)
    try:
        # timeout=0.05, poll_interval=0.05 -> poll 1 at t~0, sleep ~0.05, poll 2 at t>=deadline (final=True)
        if asynchronous:
            async with AsyncHotLoadClient(
                socket_path=sock_path, request_timeout_sec=5.0, retry_interval_sec=0
            ) as client:
                with pytest.raises(HotLoadCommitTimeoutError):
                    await client.commit(
                        WRITABLE_ID, tags=["v1"], timeout_sec=0.05, poll_interval_sec=0.05
                    )
        else:
            with HotLoadClient(
                socket_path=sock_path, request_timeout_sec=5.0, retry_interval_sec=0
            ) as client:
                with pytest.raises(HotLoadCommitTimeoutError):
                    client.commit(
                        WRITABLE_ID, tags=["v1"], timeout_sec=0.05, poll_interval_sec=0.05
                    )
        # Confirmed: final poll WAS sent to the server, server returned COMMITTED in 10ms,
        # yet commit() raised HotLoadCommitTimeoutError because _attempt_timeout passed 1ms!
        assert polls == 2
    finally:
        _stop_uds_server(server, thread)


# 2. Daemon restart leaves stale HTTP/1.1 keep-alive connection in httpx pool
def test_daemon_restart_breaks_close_and_reopen_on_real_unix_socket(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "hl_restart.sock"
    server2_requests: list[tuple[str, str]] = []

    def make_handler(log_to: list[tuple[str, str]] | None = None):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def address_string(self) -> str:
                return "unix"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _send_json(self, status: int, body: dict[str, Any] | None = None) -> None:
                raw = b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                if body is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if log_to is not None:
                    log_to.append(("POST", self.path))
                self._send_json(202, WRITABLE_ATTACHMENT)

            def do_DELETE(self) -> None:
                if log_to is not None:
                    log_to.append(("DELETE", self.path))
                self._send_json(204)

        return Handler

    s1, t1 = _start_uds_server(sock_path, make_handler())
    errors: list[HotLoadError] = []
    client = HotLoadClient(socket_path=sock_path, request_timeout_sec=5.0)
    try:
        vol = SharedVolume.open(
            client, SOURCE, target="kernels", tag="v1", fail_open=False, on_error=errors.append
        )
        assert vol is not None

        # Simulate hotloadd restart: shutdown old daemon, unlink/rebind new daemon
        _stop_uds_server(s1, t1)
        # Note: force-close any lingering server-side handler sockets by waiting briefly
        s2, t2 = _start_uds_server(sock_path, make_handler(server2_requests))
        try:
            # Close (DELETE) hits stale pooled keep-alive connection!
            vol.close(timeout_sec=5.0)
        finally:
            _stop_uds_server(s2, t2)
    finally:
        client.close()

    # Check whether DELETE reached server2 or failed with HotLoadConnectionError
    print(f"\n[RESTART TEST] errors={errors!r}, server2_requests={server2_requests!r}")


# 3. Abandoned FAILED attachment permanently wedges target on subsequent SharedVolume.open()
def test_abandoned_failed_attachment_wedges_target_permanently() -> None:
    failed_att = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            if len(calls) == 1:
                raise httpx.ReadTimeout("attach timed out; daemon journaled FAILED")
            return httpx.Response(
                409,
                json={
                    "code": "TARGET_IN_USE",
                    "message": 'Hot Load target "kernels" is already in use',
                    "retryable": False,
                },
            )
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": [failed_att]})
        raise AssertionError(f"unexpected {request.method}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )

    # Boot 1: attach times out, adoption sees FAILED -> raises HotLoadTimeoutError, never detaches
    with pytest.raises(HotLoadTimeoutError):
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1", timeout_sec=5.0)

    # Boot 2 (worker restart): gets TARGET_IN_USE, sees FAILED -> NEVER detaches -> permanently wedged!
    with pytest.raises(HotLoadAPIError) as exc:
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1", timeout_sec=5.0)
    assert exc.value.code == "TARGET_IN_USE"
    assert ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}") not in calls


# 4. COMMIT_IN_FLIGHT with retryable=True bypasses _detach_with_retry poll_interval_sec and min floor
def test_commit_in_flight_retryable_true_bypasses_detach_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    deletes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal deletes
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        deletes += 1
        if deletes <= 3:
            return httpx.Response(
                409,
                json={
                    "code": "COMMIT_IN_FLIGHT",
                    "message": "commit in flight",
                    "retryable": True,
                },
            )
        return httpx.Response(204)

    # Default retry_interval_sec=0.1, caller requests poll_interval_sec=0.02
    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=2,
        retry_interval_sec=0.1,
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    vol.close(timeout_sec=5.0, poll_interval_sec=0.02)

    # Instead of 3 x 0.02s = 0.06s, _request slept 0.1s twice before _detach_with_retry saw it!
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.1), pytest.approx(0.02)]

    # And with retry_after_sec=0 and retry_interval_sec=0: _request busy-spins without floor!
    sleeps.clear()
    deletes = 0

    def zero_handler(request: httpx.Request) -> httpx.Response:
        nonlocal deletes
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        deletes += 1
        if deletes <= 3:
            return httpx.Response(
                409,
                json={
                    "code": "COMMIT_IN_FLIGHT",
                    "message": "commit in flight",
                    "retryable": True,
                    "retry_after_sec": 0,
                },
            )
        return httpx.Response(204)

    client2 = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(zero_handler), base_url="http://bdn.local"
        ),
        max_retries=2,
        retry_interval_sec=0.0,
    )
    vol2 = SharedVolume.open(client2, SOURCE, target="kernels", tag="v1")
    vol2.close(timeout_sec=5.0)
    # _request fired 3 deletes with ZERO sleep (two 0.0s sleeps) before _detach_with_retry floored to 0.1s
    assert sleeps == [0.0, 0.0, pytest.approx(0.1)]


# 5. _cleanup_if_closed ignores cancel, blocking cancelled commit for 2s on COMMIT_IN_FLIGHT
def test_cleanup_if_closed_ignores_cancel_and_blocks_2s() -> None:
    in_commit = threading.Event()
    release_commit = threading.Event()
    cancel = threading.Event()
    deletes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal deletes
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        if request.method == "POST" and request.url.path.endswith(":commit"):
            in_commit.set()
            release_commit.wait(timeout=5.0)
            return httpx.Response(202, json=COMMITTING)
        if request.method == "DELETE":
            deletes += 1
            return httpx.Response(
                409,
                json={
                    "code": "COMMIT_IN_FLIGHT",
                    "message": "busy",
                    "retryable": False,
                },
            )
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1", fail_open=True)
    assert vol is not None

    commit_elapsed: list[float] = []

    def run_commit() -> None:
        t0 = time.monotonic()
        vol.commit(lambda _: True, timeout_sec=30.0, poll_interval_sec=0.05, cancel=cancel)
        commit_elapsed.append(time.monotonic() - t0)

    t = threading.Thread(target=run_commit)
    t.start()
    assert in_commit.wait(timeout=2.0)

    # Another thread calls close() with a short timeout -> times out waiting on _commit_lock, sets _closed=True
    vol.close(timeout_sec=0.05)

    # Worker exits: cancel is set and POST :commit returns COMMITTING
    cancel.set()
    t_cancel = time.monotonic()
    release_commit.set()
    t.join(timeout=5.0)
    post_cancel_block = time.monotonic() - t_cancel

    # Even though cancel was ALREADY SET, commit()'s _cleanup_if_closed blocked ~2.0s retrying DELETE!
    assert post_cancel_block >= 1.8
    assert deletes >= 10


# 6. Fallback read-only POST after 403/CLAIM_HELD silently steals ownership & drops watch policy
def test_fallback_read_only_moves_existing_ro_attachment_and_detaches_on_close() -> None:
    # Per wire contract (_client.py:18-20), POST on an existing RO target of the same volume
    # moves it in place and returns 202 (NOT TARGET_IN_USE).
    existing_ro = {**READ_ATTACHMENT, "update_policy": "watch"}
    # Daemon honors omitted update_policy as default "pinned" per README:179
    moved_ro = {**READ_ATTACHMENT, "revision": 3, "update_policy": "pinned"}
    seen: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST":
            if body and body.get("mode") == "writable":
                return httpx.Response(
                    403,
                    json={
                        "code": "PERMISSION_DENIED",
                        "message": "no write grant",
                        "retryable": False,
                    },
                )
            return httpx.Response(202, json=moved_ro)
        if request.method == "DELETE":
            return httpx.Response(204)
        raise AssertionError(request.method)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    assert vol.writable is False
    # Policy silently dropped from "watch" to "pinned"!
    assert existing_ro["update_policy"] == "watch"
    assert vol.attachment.update_policy == "pinned"
    vol.close()
    # And close() DETACHED the pre-existing read-only attachment!
    assert ("DELETE", f"/v1/hotload/volumes/{READ_ID}", None) in seen
