from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path

import httpx

from baseten.bdn.hotload import HotLoadClient, HotLoadError, SharedVolume

SOURCE = "bdn:cache/kernels:v1"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
FRESH_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4Y"
WRITABLE_ATT = {
    "id": WRITABLE_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}
FRESH_ATT = {
    "id": FRESH_ID,
    "revision": 4,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels-fresh",
    "state": "READY",
    "mode": "writable",
}
REF_MOVED = {
    "state": "failed",
    "files_open_for_write": 0,
    "bytes_written": "1",
    "bytes_dirty": "0",
    "bytes_staged": "0",
    "bytes_uploaded": "0",
    "upload_rate_bytes_per_sec": "0",
    "error": {"code": "REF_MOVED", "message": "tag moved", "retryable": False},
}


def test_3b_race_close_fresh_returns_right_before_deadline() -> None:
    # Fresh attach succeeds at t=0.098s (just under 0.1s deadline), close() raced during attach,
    # then cleanup DELETE runs after deadline -> 0 DELETEs sent for FRESH_ID, vol.close() retry is no-op!
    seen: list[tuple[str, str]] = []
    vol_holder: list[SharedVolume] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            if len(seen) == 1:
                return httpx.Response(202, json=WRITABLE_ATT)
            vol_holder[0].close()
            # Sleep until ~1ms before deadline (deadline = t0 + 0.10, attach_deadline = t0 + 0.08)
            time.sleep(0.075)
            return httpx.Response(202, json=FRESH_ATT)
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        return httpx.Response(204)

    # Also test exact clock where fresh attach finishes at deadline=10.0 via adoption!
    now = [0.0]

    def handler_clock(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            if len(seen) == 1:
                return httpx.Response(202, json=WRITABLE_ATT)
            vol_holder[0].close()
            # Attach times out at attach_deadline=8.0, then adoption GET completes at t=10.0!
            now[0] = 8.0
            raise httpx.ReadTimeout("lost attach response")
        if request.method == "GET" and request.url.path == "/v1/hotload/volumes":
            now[0] = 10.0  # completes right at deadline!
            return httpx.Response(200, json={"volumes": [FRESH_ATT]})
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        return httpx.Response(204)

    import baseten.bdn.hotload._client as client_mod
    import baseten.bdn.hotload._shared as shared_mod

    orig_c, orig_s = client_mod.time.monotonic, shared_mod.time.monotonic
    client_mod.time.monotonic = lambda: now[0]
    shared_mod.time.monotonic = lambda: now[0]
    try:
        seen.clear()
        client = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(handler_clock), base_url="http://bdn.local"
            ),
            retry_interval_sec=0,
        )
        vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
        assert vol is not None
        vol_holder.append(vol)
        exc: BaseException | None = None
        try:
            vol.commit(lambda _: True, timeout_sec=10.0)
        except HotLoadError as e:
            exc = e
        # Now retry close()!
        vol.close()
        print(
            f"[S3b exact clock adoption at deadline] exc={exc!r} requests={seen} "
            f"vol._detached={vol._detached} vol.attachment.id={vol.attachment.id}"
        )
    finally:
        client_mod.time.monotonic = orig_c
        shared_mod.time.monotonic = orig_s


def test_real_uds_slow_body_overrun() -> None:
    sock_path = Path(".neon/review-final/test.sock")
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def serve() -> None:
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            # Send headers at t=0.25s (under 0.30s timeout)
            time.sleep(0.25)
            body = json.dumps(WRITABLE_ATT).encode()
            hdr = (
                f"HTTP/1.1 202 Accepted\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"\r\n"
            ).encode()
            conn.sendall(hdr)
            # Then stall body for 0.25s (under per-recv 0.30s read timeout, total 0.50s > 0.30s!)
            time.sleep(0.25)
            conn.sendall(body)
        except OSError:
            pass
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        with HotLoadClient(
            socket_path=sock_path, request_timeout_sec=0.3, max_retries=0
        ) as client:
            t0 = time.monotonic()
            exc: BaseException | None = None
            try:
                client.attach(SOURCE, target="kernels")
            except BaseException as e:
                exc = e
            elapsed = time.monotonic() - t0
            print(
                f"[Real UDS sync _send_bounded overrun] timeout=0.300s elapsed={elapsed:.3f}s exc={type(exc).__name__}"
            )
    finally:
        t.join(timeout=2.0)
        if sock_path.exists():
            sock_path.unlink()


if __name__ == "__main__":
    test_3b_race_close_fresh_returns_right_before_deadline()
    test_real_uds_slow_body_overrun()
