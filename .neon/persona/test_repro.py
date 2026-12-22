"""Scratch reproduction tests for baseten-bdn PR #33 persona review.

Each test asserts the CURRENT buggy behavior so a passing run confirms the
reproduction is real and exact.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload import (
    HotLoadAPIError,
    HotLoadClient,
    HotLoadCommitTimeoutError,
    HotLoadTimeoutError,
    SharedVolume,
)

SOURCE = "bdn:cache/kernels:v1"
OTHER_TAG = "bdn:cache/kernels:v2"
DIGEST = "b3:" + "a" * 64
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
READ_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8GTM"
FAILED_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8FAI"


def _write_block(state: str, **extra: Any) -> dict[str, Any]:
    return {
        "state": state,
        "files_open_for_write": 0,
        "bytes_written": "0",
        "bytes_dirty": "0",
        "bytes_staged": "0",
        "bytes_uploaded": "0",
        "upload_rate_bytes_per_sec": "0",
        **extra,
    }


WRITABLE_ATT = {
    "id": WRITABLE_ID,
    "revision": 1,
    "source": SOURCE,
    "pinned_source": "bdn:cache/kernels@b3:" + "1" * 64,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}

COMMITTING = _write_block("committing")
COMMITTED = _write_block(
    "committed",
    committed={"digest": DIGEST, "sequence": "1", "tags": ["v1"]},
)


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_unix_server(
    tmp_path: Path, handler_cls: type[http.server.BaseHTTPRequestHandler]
) -> tuple[Path, _UnixServer, threading.Thread]:
    sock_path = tmp_path / "hotload.sock"
    server = _UnixServer(str(sock_path), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return sock_path, server, thread


# ---------------------------------------------------------------------------
# Finding 1: _await_commit final poll runs with 1ms (0.001s) socket timeout
# ---------------------------------------------------------------------------
def test_repro_1_final_poll_1ms_timeout_fails_on_real_unix_socket(
    tmp_path: Path,
) -> None:
    polls = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = json.dumps(COMMITTING).encode()
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            nonlocal polls
            polls += 1
            if polls == 1:
                payload = {**WRITABLE_ATT, "write": COMMITTING}
            else:
                # Realistic 25ms daemon->mountd control-socket latency on final poll,
                # returning COMMITTED (the commit already finished before deadline).
                time.sleep(0.025)
                payload = {**WRITABLE_ATT, "write": COMMITTED}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

    sock_path, server, thread = _start_unix_server(tmp_path, Handler)
    try:
        with HotLoadClient(socket_path=sock_path, max_retries=0) as client:
            # poll_interval_sec=0.20, timeout_sec=0.15 -> poll 1 at t=0,
            # sleeps 0.15s to deadline, then final poll runs at t>=deadline
            # with _attempt_timeout -> 0.001s -> ReadTimeout despite COMMITTED!
            with pytest.raises(HotLoadCommitTimeoutError):
                client.commit(
                    WRITABLE_ID,
                    tags=["v1"],
                    timeout_sec=0.15,
                    poll_interval_sec=0.20,
                )
        assert polls == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Finding 2: _send_bounded blocks up to ~2x deadline when body stalls after headers
# ---------------------------------------------------------------------------
def test_repro_2_send_bounded_nearly_doubles_deadline_on_stalled_body(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "slow.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    stop = threading.Event()

    def serve() -> None:
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            with conn:
                conn.recv(4096)
                # Send headers at 0.30s (within 0.40s deadline), then stall on body.
                time.sleep(0.30)
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                )
                stop.wait(2.0)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        with HotLoadClient(
            socket_path=sock_path, request_timeout_sec=0.40, max_retries=0
        ) as client:
            start = time.monotonic()
            with pytest.raises(HotLoadTimeoutError):
                client.attach(SOURCE, target="kernels")
            elapsed = time.monotonic() - start
        # Requested timeout was 0.40s, but headers at 0.30s + fresh 0.40s body read = ~0.70s!
        assert elapsed >= 0.65, f"expected ~0.70s overrun, got {elapsed:.3f}s"
    finally:
        stop.set()
        srv.close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Finding 3: Pull-only (403) fallback or writable=False moves & detaches foreign RO mount
# ---------------------------------------------------------------------------
def test_repro_3_pull_only_fallback_moves_and_detaches_foreign_ro_mount() -> None:
    """Pod already holds a watched RO mount of :v1 owned by another component.
    Opening :v2 with writable=True on a pull-only pod gets 403 -> POST mode=read
    moves :v1 to :v2, drops watch, sets owns=True, and close() detaches it!
    """
    requests: list[tuple[str, str, dict[str, Any] | None]] = []
    # Simulated pod-local daemon holding another component's watched RO mount of :v1.
    mounted: dict[str, dict[str, Any]] = {
        "kernels": {
            "id": READ_ID,
            "revision": 1,
            "source": SOURCE,
            "pinned_source": "bdn:cache/kernels@b3:" + "1" * 64,
            "target": "kernels",
            "path": "/bdn/mounts/kernels",
            "state": "READY",
            "mode": "read",
            "update_policy": "watch",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            assert body is not None
            if body.get("mode") == "writable":
                return httpx.Response(
                    403,
                    json={
                        "code": "PERMISSION_DENIED",
                        "message": "no write grant",
                        "retryable": False,
                    },
                )
            # Wire contract (_client.py:18-20): read POST on same volume & filters
            # moves the existing RO attachment in place instead of TARGET_IN_USE.
            existing = mounted["kernels"]
            existing["revision"] += 1
            existing["source"] = body["source"]
            existing["pinned_source"] = "bdn:cache/kernels@b3:" + "2" * 64
            existing["update_policy"] = body.get("update_policy", "pinned")
            return httpx.Response(202, json=existing)
        if request.method == "DELETE":
            mounted.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    vol = SharedVolume.open(client, OTHER_TAG, target="kernels", tag="v2", fail_open=False)
    assert vol is not None
    # Foreign :v1 watched mount was silently moved to :v2 and stripped of watch...
    assert mounted["kernels"]["source"] == OTHER_TAG
    assert mounted["kernels"]["update_policy"] == "pinned"
    # ...AND close() detaches the foreign mount!
    vol.close()
    assert "kernels" not in mounted
    assert [m for m, _, _ in requests] == ["POST", "POST", "DELETE"]


# ---------------------------------------------------------------------------
# Finding 4: Failed attach near deadline or timed-out attach wedges target forever
# ---------------------------------------------------------------------------
def test_repro_4_failed_attach_at_deadline_and_timeout_wedge_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])

    failed_att = {**WRITABLE_ATT, "id": FAILED_ID, "state": "FAILED"}
    mounted: dict[str, dict[str, Any]] = {}
    deletes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            if "kernels" in mounted:
                return httpx.Response(
                    409,
                    json={
                        "code": "TARGET_IN_USE",
                        "message": "target in use",
                        "retryable": False,
                    },
                )
            # Attach finishes with FAILED right as the caller's deadline elapses.
            now[0] += 5.0
            mounted["kernels"] = failed_att
            return httpx.Response(202, json=failed_att)
        if request.method == "GET" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(200, json={"volumes": list(mounted.values())})
        if request.method == "DELETE":
            deletes.append(request.url.path)
            mounted.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(request)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=0,
    )
    # 1st open: daemon returns FAILED at t=5.0 == deadline -> cleanup skipped!
    assert (
        SharedVolume.open(client, SOURCE, target="kernels", timeout_sec=5.0, fail_open=True)
        is None
    )
    assert deletes == []  # FAILED attachment was NEVER detached!
    assert "kernels" in mounted

    # 2nd open (e.g. after worker restart): permanently blocked with TARGET_IN_USE!
    with pytest.raises(HotLoadAPIError) as exc:
        SharedVolume.open(client, SOURCE, target="kernels", timeout_sec=5.0, fail_open=False)
    assert exc.value.code == "TARGET_IN_FLIGHT" or exc.value.code == "TARGET_IN_USE"
    assert exc.value.code == "TARGET_IN_USE"


# ---------------------------------------------------------------------------
# Finding 5: close() deferring to _cleanup_if_closed drops timeout_sec & cancel
#            and _detach_with_retry ignores poll_interval on retryable COMMIT_IN_FLIGHT
# ---------------------------------------------------------------------------
def test_repro_5_cleanup_drops_close_timeout_and_cancel_and_retryable_cif(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    def fake_sleep(sec: float) -> None:
        now[0] += sec

    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    delete_times: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATT)
        if request.method == "DELETE":
            delete_times.append(now[0])
            # Daemon finishes commit at t=4.0s (within close(timeout_sec=10.0),
            # but past hardcoded _CLEANUP_TIMEOUT_SEC = 2.0s!).
            if now[0] < 4.0:
                return httpx.Response(
                    409,
                    json={
                        "code": "COMMIT_IN_FLIGHT",
                        "message": "commit in flight",
                        "retryable": True,
                    },
                )
            return httpx.Response(204)
        raise AssertionError(request)

    errors: list[Any] = []
    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0.1,
        max_retries=2,
    )
    vol = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False, on_error=errors.append
    )
    assert vol is not None

    def apply(_: Path) -> bool:
        # Caller explicitly gives close 10.0s and poll_interval_sec=0.5s.
        vol.close(timeout_sec=10.0, poll_interval_sec=0.5)
        return False

    vol.commit(apply, timeout_sec=30.0)
    # _cleanup_if_closed ignored timeout_sec=10.0, gave up at ~2.0s, and left vol un-detached!
    assert len(errors) == 1
    assert isinstance(errors[0], HotLoadAPIError) and errors[0].code == "COMMIT_IN_FLIGHT"
    assert vol._detached is False
    # Also: because COMMIT_IN_FLIGHT had retryable=True, _request hammered DELETE at
    # retry_interval_sec=0.1s (ignoring poll_interval_sec / _COMMIT_IN_FLIGHT_POLL_SEC=1.0s)!
    assert delete_times[1] - delete_times[0] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Finding 6: Forked child calling close() detaches parent's live mount
# ---------------------------------------------------------------------------
def test_repro_6_forked_child_close_detaches_parents_mount(tmp_path: Path) -> None:
    detached_ids: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = json.dumps(WRITABLE_ATT).encode()
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self) -> None:
            detached_ids.append(self.path)
            self.send_response(204)
            self.end_headers()

    sock_path, server, thread = _start_unix_server(tmp_path, Handler)
    try:
        client = HotLoadClient(socket_path=sock_path)
        vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
        assert vol is not None
        pid = os.fork()
        if pid == 0:
            try:
                vol.close()
                os._exit(0)
            except BaseException:
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        # Parent is still using vol, yet child's close() detached the pod's live mount!
        assert detached_ids == [f"/v1/hotload/volumes/{WRITABLE_ID}"]
        client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Finding 7: _canonical_source fails to match digest refs with/without b3: prefix
# ---------------------------------------------------------------------------
def test_repro_7_canonical_source_misses_b3_prefix_normalization() -> None:
    from baseten.bdn.hotload._shared import _canonical_source

    bare = "bdn:cache/kernels@" + "a" * 64
    prefixed = "bdn:cache/kernels@b3:" + "a" * 64
    assert _canonical_source(bare) != _canonical_source(prefixed)
