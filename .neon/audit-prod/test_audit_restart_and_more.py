from __future__ import annotations

import http.server
import json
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
    HotLoadConnectionError,
    HotLoadError,
    SharedVolume,
)

SOURCE = "bdn:cache/kernels:v1"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
WRITABLE_ATTACHMENT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}


class _TrackingUnixHTTPServer(
    socketserver.ThreadingMixIn, socketserver.UnixStreamServer
):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.active_sockets: list[socket.socket] = []

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        self.active_sockets.append(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            if request in self.active_sockets:
                self.active_sockets.remove(request)

    def kill_like_daemon_exit(self) -> None:
        self.shutdown()
        self.server_close()
        for sock in list(self.active_sockets):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


def _make_handler(log_to: list[tuple[str, str]]):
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
            log_to.append(("POST", self.path))
            self._send_json(202, WRITABLE_ATTACHMENT)

        def do_DELETE(self) -> None:
            log_to.append(("DELETE", self.path))
            self._send_json(204)

    return Handler


def test_real_daemon_restart_stale_keepalive_on_close_and_open(tmp_path: Path) -> None:
    sock_path = tmp_path / "hl_real_restart.sock"
    s1_log: list[tuple[str, str]] = []
    s2_log: list[tuple[str, str]] = []

    s1 = _TrackingUnixHTTPServer(str(sock_path), _make_handler(s1_log))
    t1 = threading.Thread(target=s1.serve_forever, daemon=True)
    t1.start()

    errors: list[HotLoadError] = []
    client = HotLoadClient(socket_path=sock_path, request_timeout_sec=5.0)
    try:
        vol = SharedVolume.open(
            client,
            SOURCE,
            target="kernels",
            tag="v1",
            fail_open=False,
            on_error=errors.append,
        )
        assert vol is not None
        assert s1_log == [("POST", "/v1/hotload/volumes")]

        # Real daemon exit: closes all accepted sockets + unlinks + new daemon binds
        s1.kill_like_daemon_exit()
        t1.join(timeout=5.0)
        if sock_path.exists():
            sock_path.unlink()

        s2 = _TrackingUnixHTTPServer(str(sock_path), _make_handler(s2_log))
        t2 = threading.Thread(target=s2.serve_forever, daemon=True)
        t2.start()
        try:
            # 1) vol.close() sends DELETE on the pooled client
            vol.close(timeout_sec=5.0)
            print(f"\n[AFTER CLOSE] errors={errors!r}, s2_log={s2_log!r}")

            # 2) Test POST attach after another restart!
            # First do an open on s2 so httpx has a pooled connection to s2
            vol2 = SharedVolume.open(
                client, SOURCE, target="kernels", tag="v1", fail_open=False
            )
            assert vol2 is not None
        finally:
            s2.kill_like_daemon_exit()
            t2.join(timeout=5.0)

        if sock_path.exists():
            sock_path.unlink()
        s3_log: list[tuple[str, str]] = []
        s3 = _TrackingUnixHTTPServer(str(sock_path), _make_handler(s3_log))
        t3 = threading.Thread(target=s3.serve_forever, daemon=True)
        t3.start()
        try:
            try:
                SharedVolume.open(
                    client, SOURCE, target="kernels2", tag="v1", fail_open=False
                )
                post_err = None
            except HotLoadError as e:
                post_err = e
            print(f"[AFTER POST] post_err={post_err!r}, s3_log={s3_log!r}")
        finally:
            s3.kill_like_daemon_exit()
            t3.join(timeout=5.0)
    finally:
        client.close()


def test_retry_after_ref_moved_reattach_timeout_or_failed_cleanup_ignores_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify that on HotLoadAttachError during _retry_after_ref_moved, cleanup ignores cancel
    # and on retry_after_sec > request_timeout_sec with larger timeout_sec, _retry_pause caps at request_timeout_sec.
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                503,
                json={
                    "code": "UNAVAILABLE",
                    "message": "busy",
                    "retryable": True,
                    "retry_after_sec": 10.0,
                },
            )
        return httpx.Response(202, json=WRITABLE_ATTACHMENT)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        request_timeout_sec=2.0,
    )
    vol = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", timeout_sec=30.0
    )
    assert vol is not None
    # Daemon asked for retry_after_sec=10.0 within 30.0s timeout,
    # but _retry_pause capped it at client.options.request_timeout_sec=2.0!
    assert sleeps == [pytest.approx(2.0)]


def test_canonical_source_digest_prefix_mismatch() -> None:
    from baseten.bdn.hotload._shared import _canonical_source

    hex64 = "a" * 64
    # VolumeRef accepts optional b3: prefix; daemon returns b3: prefix
    assert _canonical_source(f"bdn:cache/kernels@{hex64}") != _canonical_source(
        f"bdn:cache/kernels@b3:{hex64}"
    )
