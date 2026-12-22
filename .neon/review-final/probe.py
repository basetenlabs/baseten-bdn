from __future__ import annotations

import asyncio
import gzip
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx

from baseten.bdn.hotload import (
    AsyncHotLoadClient,
    HotLoadAttachError,
    HotLoadClient,
    HotLoadError,
    HotLoadTimeoutError,
    SharedVolume,
)

SOURCE = "bdn:cache/kernels:v1"
PINNED_V1 = "bdn:cache/kernels@b3:" + "1" * 64
READ_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8GTM"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
FRESH_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4Y"

READ_ATT = {
    "id": READ_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "pinned_source": PINNED_V1,
    "state": "READY",
}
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
COMMITTED_V1 = {
    "state": "committed",
    "files_open_for_write": 0,
    "bytes_written": "1",
    "bytes_dirty": "0",
    "bytes_staged": "0",
    "bytes_uploaded": "1",
    "upload_rate_bytes_per_sec": "0",
    "committed": {"digest": "b3:" + "a" * 64, "sequence": "1", "tags": ["v1"]},
}
COMMITTING = {
    "state": "committing",
    "files_open_for_write": 0,
    "bytes_written": "1",
    "bytes_dirty": "0",
    "bytes_staged": "1",
    "bytes_uploaded": "0",
    "upload_rate_bytes_per_sec": "0",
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


def test_1_cancel_while_waiting_for_commit_lock() -> None:
    started = threading.Event()
    release = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATT)
        return httpx.Response(202, json=COMMITTED_V1)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    assert vol is not None

    def slow_apply(_: Path) -> bool:
        started.set()
        release.wait(timeout=2.0)
        return False

    t1 = threading.Thread(target=lambda: vol.commit(slow_apply, timeout_sec=5.0))
    t1.start()
    assert started.wait(timeout=1.0)

    cancel = threading.Event()
    cancel.set()  # ALREADY cancelled before commit() is even called!
    t0 = time.monotonic()
    exc: BaseException | None = None
    try:
        vol.commit(lambda _: True, timeout_sec=0.5, cancel=cancel)
    except BaseException as e:
        exc = e
    elapsed = time.monotonic() - t0
    release.set()
    t1.join(timeout=2.0)
    print(f"[S1 cancel waiting on _commit_lock] elapsed={elapsed:.3f}s exc={exc!r}")


def test_2_ownership_repin_failed_detaches_unowned() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if len(seen) == 1:
            return httpx.Response(
                409,
                json={
                    "code": "TARGET_IN_USE",
                    "message": "in use",
                    "retryable": False,
                },
            )
        if len(seen) == 2:
            return httpx.Response(200, json={"volumes": [READ_ATT]})
        if len(seen) == 3:
            # Re-pin returns FAILED on another caller's READ_ID
            return httpx.Response(202, json={**READ_ATT, "state": "FAILED"})
        return httpx.Response(204)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    try:
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    except HotLoadAttachError:
        pass
    print(f"[S2 ownership repin FAILED] requests={seen}")


def test_3_race_close_during_ref_moved_leaks_fresh() -> None:
    # Subcase A: commit deadline expired (or nearly expired) when fresh attach returns,
    # OR cleanup DELETE fails transiently.
    seen: list[tuple[str, str]] = []
    vol_holder: list[SharedVolume] = []
    errors: list[HotLoadError] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            if len(seen) == 1:
                return httpx.Response(202, json=WRITABLE_ATT)
            # Race: close() runs while fresh attach is in flight
            vol_holder[0].close()
            # And fresh attach finishes after commit's deadline (e.g. slow response or transient delete error)
            return httpx.Response(202, json=FRESH_ATT)
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        if request.method == "DELETE" and request.url.path.endswith(WRITABLE_ID):
            return httpx.Response(204)
        if request.method == "DELETE" and request.url.path.endswith(FRESH_ID):
            # Transient error during cleanup detach
            return httpx.Response(
                503,
                json={"code": "UNAVAILABLE", "message": "busy", "retryable": False},
            )
        return httpx.Response(204)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", on_error=errors.append
    )
    assert vol is not None
    vol_holder.append(vol)
    try:
        vol.commit(lambda _: True, timeout_sec=5.0)
    except HotLoadError:
        pass
    # Now caller retries close() as documented ("can be retried if detach fails")!
    vol.close()
    print(
        f"[S3a race close + cleanup DELETE fails] requests={seen} "
        f"vol.attachment.id={vol.attachment.id} on_error={errors}"
    )

    # Subcase B: commit deadline expired right when fresh attach finishes (e.g. slow header/adopt)
    seen2: list[tuple[str, str]] = []
    vol_holder2: list[SharedVolume] = []

    def handler2(request: httpx.Request) -> httpx.Response:
        seen2.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            if len(seen2) == 1:
                return httpx.Response(202, json=WRITABLE_ATT)
            vol_holder2[0].close()
            time.sleep(0.12)
            return httpx.Response(202, json=FRESH_ATT)
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED)
        return httpx.Response(204)

    client2 = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler2), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol2 = SharedVolume.open(client2, SOURCE, target="kernels", tag="v1")
    assert vol2 is not None
    vol_holder2.append(vol2)
    try:
        vol2.commit(lambda _: True, timeout_sec=0.1)
    except HotLoadError as e:
        pass
    vol2.close()
    print(
        f"[S3b race close + fresh at deadline] requests={seen2} "
        f"vol2.attachment.id={vol2.attachment.id}"
    )


def test_4_gzip_in_send_bounded() -> None:
    payload = json.dumps(READ_ATT).encode()
    gz = gzip.compress(payload)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            202,
            content=gz,
            headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
        )

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    try:
        att = client.attach(SOURCE, target="kernels")
        print(f"[S4 gzip in _send_bounded] OK: {att.id}")
    except BaseException as e:
        print(f"[S4 gzip in _send_bounded] FAILED: {type(e).__name__}: {e}")


async def test_5_async_send_bounded_deadline_overrun() -> None:
    class SlowBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            await asyncio.sleep(0.45)
            yield json.dumps(READ_ATT).encode()

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.15)
        return httpx.Response(202, stream=SlowBody())

    client = AsyncHotLoadClient(
        http_client_override=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        request_timeout_sec=0.2,
        max_retries=0,
    )
    t0 = time.monotonic()
    exc: BaseException | None = None
    try:
        await client.attach(SOURCE, target="kernels")
    except BaseException as e:
        exc = e
    elapsed = time.monotonic() - t0
    print(
        f"[S5 async _async_send_bounded overrun] timeout=0.200s elapsed={elapsed:.3f}s exc={type(exc).__name__}"
    )


def test_6_close_poll_interval_floored_by_retry_interval() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATT)
        calls += 1
        return httpx.Response(
            409,
            json={"code": "COMMIT_IN_FLIGHT", "message": "busy", "retryable": False},
        )

    # Default retry_interval_sec = 0.1
    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    assert vol is not None
    t0 = time.monotonic()
    vol.close(timeout_sec=0.09, poll_interval_sec=0.01)
    elapsed = time.monotonic() - t0
    print(
        f"[S6 close poll_interval=0.01 with default retry_interval=0.1, timeout=0.09] "
        f"deletes={calls} elapsed={elapsed:.3f}s"
    )


def test_7_nan_timeout_and_poll() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, json=WRITABLE_ATT)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    try:
        vol = SharedVolume.open(
            client, SOURCE, target="kernels", tag="v1", timeout_sec=float("nan")
        )
        print(f"[S7 nan timeout_sec] DID NOT RAISE ValueError! vol={vol}")
    except BaseException as e:
        print(f"[S7 nan timeout_sec] raised {type(e).__name__}: {e}")


def test_9_await_commit_final_poll_real_clock() -> None:
    polls = 0
    t_start = [0.0]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "POST":
            t_start[0] = time.monotonic()
            return httpx.Response(202, json=COMMITTING)
        polls += 1
        # Commit completes right as the final poll happens (after the sleep to deadline)
        if polls == 2:
            return httpx.Response(200, json={**WRITABLE_ATT, "write": COMMITTED_V1})
        return httpx.Response(200, json={**WRITABLE_ATT, "write": COMMITTING})

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    try:
        v = client.commit(WRITABLE_ID, tags=("v1",), timeout_sec=0.05)
        print(f"[S9 real clock final poll] OK: {v} polls={polls}")
    except BaseException as e:
        print(
            f"[S9 real clock final poll] FAILED despite 200 COMMITTED! polls={polls} "
            f"exc={type(e).__name__}: {e} cause={e.__cause__!r}"
        )


def test_10_readme_example_and_open_type() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATT)
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=COMMITTED_V1)
        return httpx.Response(204)

    with HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    ) as hotload:
        volume = SharedVolume.open(
            hotload,
            "bdn:cache/kernels:v1",
            target="kernels",
            tag="v1",
            timeout_sec=30.0,
            fail_open=True,
        )
        if volume is not None:
            with volume:
                assert volume.path == Path("/bdn/mounts/kernels")
                if volume.writable:

                    def apply(mount: Path) -> bool:
                        return True

                    ver = volume.commit(apply, timeout_sec=60.0)
                    assert ver is not None
    print(f"[S10 README example] OK requests={seen}")


if __name__ == "__main__":
    test_1_cancel_while_waiting_for_commit_lock()
    test_2_ownership_repin_failed_detaches_unowned()
    test_3_race_close_during_ref_moved_leaks_fresh()
    test_4_gzip_in_send_bounded()
    asyncio.run(test_5_async_send_bounded_deadline_overrun())
    test_6_close_poll_interval_floored_by_retry_interval()
    test_7_nan_timeout_and_poll()
    test_9_await_commit_final_poll_real_clock()
    test_10_readme_example_and_open_type()
