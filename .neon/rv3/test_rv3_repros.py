from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload import (
    AsyncHotLoadClient,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadClient,
    HotLoadCommitTimeoutError,
    HotLoadConnectionError,
    HotLoadTimeoutError,
    SharedVolume,
)
from baseten.bdn.hotload import _client as hotload_client_mod
from baseten.bdn.hotload._client import SOCKET_BASE_URL

SOURCE = "bdn:cache/kernels:v1"
PINNED = "bdn:cache/kernels@b3:" + "1" * 64
WRITABLE_ID = "vol_01WRITABLE0000000000000001"
FRESH_ID = "vol_01FRESH0000000000000000002"
READ_ID = "vol_01READ00000000000000000003"

WRITABLE_ATT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "revision": 1,
    "source": SOURCE,
    "pinned_source": PINNED,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}

FRESH_WRITABLE_ATT: dict[str, Any] = {
    **WRITABLE_ATT,
    "id": FRESH_ID,
    "revision": 2,
}

READ_ATT: dict[str, Any] = {
    "id": READ_ID,
    "revision": 1,
    "source": SOURCE,
    "pinned_source": PINNED,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "read",
}

COMMITTING: dict[str, Any] = {
    "state": "committing",
    "files_open_for_write": 0,
    "bytes_written": 10,
    "bytes_dirty": 0,
    "bytes_staged": 10,
    "bytes_uploaded": 0,
    "upload_rate_bytes_per_sec": 0,
}

REF_MOVED: dict[str, Any] = {
    **COMMITTING,
    "state": "failed",
    "error": {"code": "REF_MOVED", "message": "ref moved", "retryable": False},
}

TARGET_IN_USE = {
    "code": "TARGET_IN_USE",
    "message": "target is in use",
    "retryable": False,
}


def _short_sock_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="s-", dir=Path(__file__).parent))


def _start_raw_unix_server(
    handler: Any,
) -> tuple[Path, threading.Event, socket.socket, threading.Thread, Path]:
    d = _short_sock_dir()
    sock_path = d / "hl.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    stop = threading.Event()

    def serve() -> None:
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            t = threading.Thread(target=handler, args=(conn, stop), daemon=True)
            t.start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return sock_path, stop, srv, thread, d


def _stop_raw_unix_server(
    stop: threading.Event, srv: socket.socket, thread: threading.Thread, d: Path
) -> None:
    stop.set()
    srv.close()
    thread.join(timeout=2.0)
    shutil.rmtree(d, ignore_errors=True)


def test_repro_1a_bound_network_read_cancel_leaks_read_timeout() -> None:
    """When cancel fires during orig_read(timeout=0.1) on a real Unix socket,
    _bound_network_read:1044 fails `not _is_cancelled(cancel)` and re-raises
    httpcore.ReadTimeout -> httpx.ReadTimeout -> 'timed out' instead of 'cancelled'."""
    cancel = threading.Event()
    headers_sent = threading.Event()

    def handle(conn: socket.socket, stop: threading.Event) -> None:
        with conn:
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 202 Accepted\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 500\r\n\r\n"
            )
            headers_sent.set()
            stop.wait(5.0)

    sock_path, stop, srv, thread, d = _start_raw_unix_server(handle)
    try:

        def trigger_cancel() -> None:
            headers_sent.wait(2.0)
            time.sleep(0.03)
            cancel.set()

        canceller = threading.Thread(target=trigger_cancel, daemon=True)
        canceller.start()

        with HotLoadClient(
            socket_path=sock_path, request_timeout_sec=5.0, max_retries=0
        ) as client:
            start = time.monotonic()
            with pytest.raises(HotLoadTimeoutError) as raised:
                SharedVolume.open(
                    client,
                    SOURCE,
                    target="kernels",
                    tag="v1",
                    timeout_sec=5.0,
                    fail_open=False,
                    cancel=cancel,
                )
            elapsed = time.monotonic() - start
        canceller.join(timeout=2.0)

        # Woke up promptly (~0.1s slice), proving _bound_network_read ran,
        # YET misclassified the cancellation as httpx.ReadTimeout ("timed out").
        assert elapsed < 0.5
        assert isinstance(raised.value.__cause__, httpx.ReadTimeout)
        assert "timed out" in str(raised.value)
        assert "cancelled" not in str(raised.value)
    finally:
        _stop_raw_unix_server(stop, srv, thread, d)


def test_repro_1b_bound_network_read_cancel_after_swap_in_flight_raises_api_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a prior SWAP_IN_FLIGHT, cancel during body read leaks httpcore.ReadTimeout,
    which _request_failure:1436 turns into HotLoadAPIError('SWAP_IN_FLIGHT') instead of
    HotLoadTimeoutError('... was cancelled.')."""
    monkeypatch.setattr(hotload_client_mod, "_IN_FLIGHT_POLL_INTERVAL_SEC", 0.01)
    cancel = threading.Event()
    headers_sent = threading.Event()
    req_count = 0
    lock = threading.Lock()

    def handle(conn: socket.socket, stop: threading.Event) -> None:
        nonlocal req_count
        with conn:
            while not stop.is_set():
                conn.settimeout(0.2)
                try:
                    data = conn.recv(4096)
                except TimeoutError:
                    continue
                if not data:
                    return
                with lock:
                    req_count += 1
                    n = req_count
                if n == 1:
                    body = json.dumps(
                        {
                            "code": "SWAP_IN_FLIGHT",
                            "message": "swap running",
                            "retryable": True,
                        }
                    ).encode()
                    conn.sendall(
                        b"HTTP/1.1 409 Conflict\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\n\r\n".encode()
                        + body
                    )
                else:
                    conn.sendall(
                        b"HTTP/1.1 202 Accepted\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 500\r\n\r\n"
                    )
                    headers_sent.set()
                    stop.wait(5.0)
                    return

    sock_path, stop, srv, thread, d = _start_raw_unix_server(handle)
    try:

        def trigger_cancel() -> None:
            headers_sent.wait(2.0)
            time.sleep(0.03)
            cancel.set()

        canceller = threading.Thread(target=trigger_cancel, daemon=True)
        canceller.start()

        with HotLoadClient(
            socket_path=sock_path,
            request_timeout_sec=5.0,
            max_retries=0,
            retry_interval_sec=0.0,
        ) as client:
            with pytest.raises(HotLoadAPIError) as raised:
                SharedVolume.open(
                    client,
                    SOURCE,
                    target="kernels",
                    writable=False,
                    timeout_sec=5.0,
                    fail_open=False,
                    cancel=cancel,
                )
        canceller.join(timeout=2.0)

        assert cancel.is_set()
        assert raised.value.code == "SWAP_IN_FLIGHT"
    finally:
        _stop_raw_unix_server(stop, srv, thread, d)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_repro_2_final_commit_poll_overruns_caller_and_client_timeout(
    asynchronous: bool,
) -> None:
    """When final=True (check_deadline=False), _request passes deadline=None to
    _attempt_timeout and _send_bounded/_async_send_bounded. Even with
    commit(timeout_sec=0.1) and request_timeout_sec=0.2, the final GET uses
    _LOOKUP_TIMEOUT_SEC (10.0s) and disables body deadline bounding."""
    get_count = 0
    lock = threading.Lock()

    def handle(conn: socket.socket, stop: threading.Event) -> None:
        nonlocal get_count
        with conn:
            while not stop.is_set():
                conn.settimeout(0.2)
                try:
                    data = conn.recv(4096)
                except TimeoutError:
                    continue
                if not data:
                    return
                first_line = data.split(b"\r\n", 1)[0]
                if first_line.startswith(b"POST "):
                    raw = json.dumps(COMMITTING).encode()
                    conn.sendall(
                        b"HTTP/1.1 202 Accepted\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(raw)}\r\n\r\n".encode()
                        + raw
                    )
                else:
                    with lock:
                        get_count += 1
                        n = get_count
                    if n == 1:
                        raw = json.dumps(
                            {**WRITABLE_ATT, "write": COMMITTING}
                        ).encode()
                        conn.sendall(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            + f"Content-Length: {len(raw)}\r\n\r\n".encode()
                            + raw
                        )
                    else:
                        # Final poll: delay headers 0.4s (> request_timeout_sec=0.2),
                        # then stall body another 0.4s before closing.
                        if stop.wait(0.4):
                            return
                        conn.sendall(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            b"Content-Length: 500\r\n\r\n"
                        )
                        stop.wait(0.4)
                        return

    sock_path, stop, srv, thread, d = _start_raw_unix_server(handle)
    try:
        start = time.monotonic()
        if asynchronous:
            async with AsyncHotLoadClient(
                socket_path=sock_path,
                request_timeout_sec=0.2,
                max_retries=0,
                retry_interval_sec=0.0,
            ) as client:
                with pytest.raises(HotLoadCommitTimeoutError):
                    await client.commit(
                        WRITABLE_ID, timeout_sec=0.1, poll_interval_sec=0.1
                    )
        else:
            with (
                HotLoadClient(
                    socket_path=sock_path,
                    request_timeout_sec=0.2,
                    max_retries=0,
                    retry_interval_sec=0.0,
                ) as client,
                pytest.raises(HotLoadCommitTimeoutError),
            ):
                client.commit(WRITABLE_ID, timeout_sec=0.1, poll_interval_sec=0.1)
        elapsed = time.monotonic() - start

        # Both timeout_sec=0.1 and request_timeout_sec=0.2 were blown past (elapsed >= 0.85s);
        # on a permanently stalled daemon this blocks 10s (headers) + 10s (body) = 20s.
        assert get_count == 2
        assert elapsed >= 0.85
    finally:
        _stop_raw_unix_server(stop, srv, thread, d)


def test_repro_3_matching_failed_detaches_other_mode() -> None:
    """_matching_failed ignores AttachmentMode, contradicting SharedVolume.open's
    contract ('On TARGET_IN_USE, never detaches another source or mode')."""
    failed_writable = {**WRITABLE_ATT, "state": "FAILED"}
    failed_read = {**READ_ATT, "state": "FAILED"}

    # 3a: Read-only open (writable=False) detaches a FAILED writable attachment.
    seen_a: list[tuple[str, str]] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        seen_a.append((request.method, request.url.path))
        if request.method == "POST" and len(seen_a) == 1:
            return httpx.Response(409, json=TARGET_IN_USE)
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": [failed_writable]})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(202, json=READ_ATT)

    c_a = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_a), base_url=SOCKET_BASE_URL
        ),
        max_retries=0,
    )
    SharedVolume.open(c_a, SOURCE, target="kernels", writable=False, fail_open=False)
    assert ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}") in seen_a

    # 3b: Writable open (writable=True) detaches a FAILED read-only attachment.
    seen_b: list[tuple[str, str]] = []

    def handler_b(request: httpx.Request) -> httpx.Response:
        seen_b.append((request.method, request.url.path))
        if request.method == "POST" and len(seen_b) == 1:
            return httpx.Response(409, json=TARGET_IN_USE)
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": [failed_read]})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(202, json=WRITABLE_ATT)

    c_b = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_b), base_url=SOCKET_BASE_URL
        ),
        max_retries=0,
    )
    SharedVolume.open(c_b, SOURCE, target="kernels", writable=True, fail_open=False)
    assert ("DELETE", f"/v1/hotload/volumes/{READ_ID}") in seen_b

    # 3c: Pull-only RO fallback (403 -> READ) detaches a FAILED writable attachment.
    seen_c: list[tuple[str, str]] = []

    def handler_c(request: httpx.Request) -> httpx.Response:
        seen_c.append((request.method, request.url.path))
        if request.method == "POST" and len(seen_c) == 1:
            return httpx.Response(
                403,
                json={
                    "code": "FORBIDDEN",
                    "message": "pull-only",
                    "retryable": False,
                },
            )
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": [failed_writable]})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(202, json=READ_ATT)

    c_c = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_c), base_url=SOCKET_BASE_URL
        ),
        max_retries=0,
    )
    SharedVolume.open(c_c, SOURCE, target="kernels", writable=True, fail_open=False)
    assert ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}") in seen_c


def test_repro_4_ref_moved_leaks_attachment_on_attach_error_and_connection_error() -> None:
    """In _retry_after_ref_moved:630, late-attachment cleanup/tracking only runs for
    HotLoadTimeoutError. On HotLoadAttachError (when _attach_or_adopt's cleanup detach
    fails) or HotLoadConnectionError (mid-response drop after daemon created the mount),
    self._detached stays True and vol.close() is a no-op, leaking the new attachment."""
    # 4a: HotLoadAttachError with failed cleanup detach.
    failed_fresh = {**FRESH_WRITABLE_ATT, "state": "FAILED"}
    deletes_a: list[str] = []
    posts_a = 0

    def handler_a(request: httpx.Request) -> httpx.Response:
        nonlocal posts_a
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            posts_a += 1
            return httpx.Response(202, json=WRITABLE_ATT if posts_a == 1 else failed_fresh)
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        if request.method == "DELETE":
            deletes_a.append(request.url.path)
            if request.url.path.endswith(WRITABLE_ID):
                return httpx.Response(204)
            return httpx.Response(
                500, json={"code": "INTERNAL", "message": "busy", "retryable": False}
            )
        raise AssertionError(request)

    c_a = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_a), base_url=SOCKET_BASE_URL
        ),
        max_retries=0,
    )
    vol_a = SharedVolume.open(c_a, SOURCE, target="kernels", tag="v1", fail_open=False)
    with pytest.raises(HotLoadAttachError):
        vol_a.commit(lambda _: True, timeout_sec=5.0)
    deletes_before_close = len(deletes_a)
    vol_a.close()
    # close() did NOT retry detaching FRESH_ID because self._detached remained True.
    assert len(deletes_a) == deletes_before_close
    assert vol_a.attachment.id == WRITABLE_ID

    # 4b: HotLoadConnectionError after daemon created FRESH_WRITABLE_ATT.
    mounted: dict[str, dict[str, Any]] = {}
    deletes_b: list[str] = []
    posts_b = 0

    def handler_b(request: httpx.Request) -> httpx.Response:
        nonlocal posts_b
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            posts_b += 1
            if posts_b == 1:
                mounted["kernels"] = WRITABLE_ATT
                return httpx.Response(202, json=WRITABLE_ATT)
            mounted["kernels"] = FRESH_WRITABLE_ATT
            raise httpx.RemoteProtocolError("daemon closed socket after creating mount")
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        if request.method == "GET" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(200, json={"volumes": list(mounted.values())})
        if request.method == "DELETE":
            deletes_b.append(request.url.path)
            att_id = request.url.path.rsplit("/", 1)[-1]
            if mounted.get("kernels", {}).get("id") == att_id:
                mounted.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(request)

    c_b = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_b), base_url=SOCKET_BASE_URL
        ),
        max_retries=0,
    )
    vol_b = SharedVolume.open(c_b, SOURCE, target="kernels", tag="v1", fail_open=False)
    with pytest.raises(HotLoadConnectionError):
        vol_b.commit(lambda _: True, timeout_sec=5.0)
    vol_b.close()
    assert mounted["kernels"]["id"] == FRESH_ID
    assert deletes_b == [f"/v1/hotload/volumes/{WRITABLE_ID}"]


def test_repro_5_cancel_blocked_during_response_header_wait() -> None:
    """_bound_network_read only wraps network_stream AFTER http_client.stream()
    receives response headers. Cancel fired during attach/detach header wait
    blocks for the full response delay (up to attach_deadline / 600s)."""
    cancel = threading.Event()
    req_received = threading.Event()

    def handle(conn: socket.socket, stop: threading.Event) -> None:
        with conn:
            conn.recv(4096)
            req_received.set()
            if stop.wait(0.7):
                return
            raw = json.dumps(WRITABLE_ATT).encode()
            conn.sendall(
                b"HTTP/1.1 202 Accepted\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(raw)}\r\n\r\n".encode()
                + raw
            )

    sock_path, stop, srv, thread, d = _start_raw_unix_server(handle)
    try:

        def trigger_cancel() -> None:
            req_received.wait(2.0)
            cancel.set()

        canceller = threading.Thread(target=trigger_cancel, daemon=True)
        canceller.start()

        with HotLoadClient(
            socket_path=sock_path, request_timeout_sec=5.0, max_retries=0
        ) as client:
            start = time.monotonic()
            with pytest.raises(HotLoadTimeoutError, match="cancelled"):
                SharedVolume.open(
                    client,
                    SOURCE,
                    target="kernels",
                    tag="v1",
                    timeout_sec=5.0,
                    fail_open=False,
                    cancel=cancel,
                )
            elapsed = time.monotonic() - start
        canceller.join(timeout=2.0)

        # Even though cancel was set immediately on request arrival, open() blocked
        # the full 0.7s waiting for headers (and would block 4.0s if server stalled).
        assert elapsed >= 0.65
    finally:
        _stop_raw_unix_server(stop, srv, thread, d)
