"""Scratch verification tests for review findings (untracked, under ./.neon/verify/)."""

from __future__ import annotations

import json
import threading
import time
import warnings
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload import (
    AsyncHotLoadClient,
    HotLoadClient,
    HotLoadCommitTimeoutError,
    HotLoadError,
    HotLoadTimeoutError,
    SharedVolume,
)
from baseten.bdn.hotload._shared import _best_effort_detach

SOURCE = "bdn:ns/cache"
WRITABLE_ID = "vol_01WRITABLE"
READ_ID = "vol_01READ"

WRITABLE_ATT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "source": SOURCE,
    "pinned_source": f"{SOURCE}@b3:aaa",
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "revision": 1,
    "mode": "writable",
}

READ_WATCH_ATT: dict[str, Any] = {
    "id": READ_ID,
    "source": SOURCE,
    "pinned_source": f"{SOURCE}@b3:aaa",
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "revision": 1,
    "mode": "read",
    "update_policy": "watch",
}

COMMITTING: dict[str, Any] = {
    "state": "committing",
    "files_open_for_write": 0,
    "bytes_written": 10,
    "bytes_dirty": 10,
    "bytes_staged": 0,
    "bytes_uploaded": 0,
    "upload_rate_bytes_per_sec": 0,
}
COMMITTED: dict[str, Any] = {
    "state": "committed",
    "files_open_for_write": 0,
    "bytes_written": 10,
    "bytes_dirty": 0,
    "bytes_staged": 0,
    "bytes_uploaded": 10,
    "upload_rate_bytes_per_sec": 10,
    "committed": {
        "sequence": 1,
        "digest": "b3:bbb",
        "source": f"{SOURCE}@b3:bbb",
        "tags": ["v1"],
        "update_head": False,
    },
}


# Finding 1a: apply_changes calls close() and overruns commit's timeout -> skips DELETE
def test_finding_1a_apply_changes_overrun_skips_delete() -> None:
    methods: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        methods.append((req.method, req.url.path))
        if req.method == "POST" and req.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATT)
        if req.method == "DELETE":
            return httpx.Response(204)
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")

    def apply_overrun(_: Path) -> bool:
        vol.close()
        time.sleep(0.08)  # overrun commit's 0.05s timeout
        return False

    assert vol.commit(apply_overrun, timeout_sec=0.05) is None
    # DELETE was skipped because min(deadline, now + 2s) <= now!
    assert ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}") not in methods
    assert vol._detached is False


# Finding 1b: concurrent close() times out -> commit() times out -> skips DELETE
def test_finding_1b_concurrent_close_and_commit_timeout_skips_delete() -> None:
    methods: list[tuple[str, str]] = []
    in_apply = threading.Event()
    release_apply = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        methods.append((req.method, req.url.path))
        if req.method == "POST" and req.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATT)
        if req.method == "DELETE":
            return httpx.Response(204)
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")

    def slow_apply(_: Path) -> bool:
        in_apply.set()
        release_apply.wait(timeout=2.0)
        return True

    commit_exc: list[BaseException] = []

    def run_commit() -> None:
        try:
            vol.commit(slow_apply, timeout_sec=0.08)
        except BaseException as exc:
            commit_exc.append(exc)

    t = threading.Thread(target=run_commit)
    t.start()
    assert in_apply.wait(timeout=1.0)
    # Concurrent close times out quickly -> sets _closed=True
    vol.close(timeout_sec=0.02)
    assert vol._closed is True
    # Wait past commit's 0.08s deadline, then let apply_changes finish
    time.sleep(0.1)
    release_apply.set()
    t.join(timeout=2.0)

    assert len(commit_exc) == 1 and isinstance(commit_exc[0], HotLoadError)
    # DELETE was skipped and mount is leaked!
    assert ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}") not in methods
    assert vol._detached is False


# Finding 2: check_deadline=False disables slow-body bounds on commit polls (sync & async)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_finding_2_slow_body_on_commit_poll_ignores_deadline(
    asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    payload = json.dumps({**WRITABLE_ATT, "write": COMMITTED}).encode()

    class SlowSyncPoll(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            for i in range(5):
                now[0] += 5.0  # 25s total body read on a 5s timeout!
                chunk = payload if i == 4 else b""
                if chunk:
                    yield chunk

    class SlowAsyncPoll(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for i in range(5):
                now[0] += 5.0
                chunk = payload if i == 4 else b""
                if chunk:
                    yield chunk

    if asynchronous:

        async def ahandler(req: httpx.Request) -> httpx.Response:
            if req.method == "POST":
                return httpx.Response(202, json=COMMITTING)
            return httpx.Response(200, stream=SlowAsyncPoll())

        aclient = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(ahandler), base_url="http://bdn.local"
            )
        )
        ver = await aclient.commit(WRITABLE_ID, tags=["v1"], timeout_sec=5.0)
    else:

        def shandler(req: httpx.Request) -> httpx.Response:
            if req.method == "POST":
                return httpx.Response(202, json=COMMITTING)
            return httpx.Response(200, stream=SlowSyncPoll())

        sclient = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(shandler), base_url="http://bdn.local"
            )
        )
        ver = sclient.commit(WRITABLE_ID, tags=["v1"], timeout_sec=5.0)

    # 25s body SUCCEEDED despite 5s timeout!
    assert ver.digest == "b3:bbb"
    assert now[0] == pytest.approx(25.0)


# Finding 3: _attempt_timeout clamps larger caller timeout_sec to options.request_timeout_sec
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_finding_3_attempt_timeout_clamps_larger_timeout_sec(
    asynchronous: bool,
) -> None:
    seen_timeouts: list[dict[str, Any]] = []

    def record(req: httpx.Request) -> httpx.Response:
        seen_timeouts.append(req.extensions.get("timeout", {}))
        return httpx.Response(202, json=COMMITTED)

    if asynchronous:

        async def ahandler(req: httpx.Request) -> httpx.Response:
            return record(req)

        aclient = AsyncHotLoadClient(
            request_timeout_sec=5.0,
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(ahandler), base_url="http://bdn.local"
            ),
        )
        await aclient.commit(WRITABLE_ID, tags=["v1"], timeout_sec=30.0)
    else:
        sclient = HotLoadClient(
            request_timeout_sec=5.0,
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(record), base_url="http://bdn.local"
            ),
        )
        sclient.commit(WRITABLE_ID, tags=["v1"], timeout_sec=30.0)

    # Caller asked for 30s, but httpx got read=5.0s!
    assert seen_timeouts[0]["read"] == pytest.approx(5.0)


# Finding 4: Public SharedVolume.__init__ KeyErrors without "tag"
def test_finding_4_public_init_keyerror_without_tag() -> None:
    from baseten.bdn.hotload._models import VolumeAttachment

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(204)),
            base_url="http://bdn.local",
        )
    )
    vol = SharedVolume(
        client,
        SOURCE,
        "kernels",
        VolumeAttachment.model_validate(WRITABLE_ATT),
        True,
        None,
        False,
        True,
        {},
    )
    with pytest.raises(KeyError, match="tag"):
        vol.commit(lambda _: True)


# Finding 7: _detach_with_retry floors poll_interval_sec up to retry_interval_sec (0.1s default)
def test_finding_7_detach_floors_poll_interval_to_retry_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        if req.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATT)
        calls += 1
        if calls == 1:
            return httpx.Response(
                409,
                json={"code": "COMMIT_IN_FLIGHT", "message": "busy", "retryable": False},
            )
        return httpx.Response(204)

    # Default retry_interval_sec=0.1
    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    vol.close(timeout_sec=5.0, poll_interval_sec=0.02)

    # Requested poll_interval_sec=0.02, actually slept 0.1!
    assert sleeps == [pytest.approx(0.1)]


# Finding 9: Passing cancel=cancel to _best_effort_detach skips DELETE when cancel is set
def test_finding_9_passing_cancel_to_cleanup_skips_delete() -> None:
    deleted = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal deleted
        deleted = True
        return httpx.Response(204)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    cancel = threading.Event()
    cancel.set()

    ok = _best_effort_detach(
        client,
        WRITABLE_ID,
        "kernels",
        time.monotonic() + 2.0,
        cancel=cancel,
    )
    assert ok is False
    assert deleted is False


# Finding 10: SharedVolume.open() re-pin watch warning points to _shared.py instead of caller
def test_finding_10_repin_watch_warning_points_inside_shared_py() -> None:
    pinned_reply = {**READ_WATCH_ATT, "update_policy": "pinned"}
    step = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return httpx.Response(
                409,
                json={"code": "TARGET_IN_USE", "message": "in use", "retryable": False},
            )
        if step == 2:
            return httpx.Response(200, json={"volumes": [READ_WATCH_ATT]})
        return httpx.Response(202, json=pinned_reply)

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        )
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1")

    assert len(caught) == 1
    assert caught[0].filename.endswith("baseten/bdn/hotload/_shared.py")
    assert caught[0].lineno == 558
