from __future__ import annotations

import http.server
import inspect
import json
import logging
import os
import signal
import socketserver
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload import (
    AttachmentMode,
    CommittedVersion,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadClient,
    HotLoadCommitError,
    HotLoadConnectionError,
    HotLoadError,
    HotLoadTimeoutError,
    SharedVolume,
)
from tests.conftest import FakeTransport, Reply

SOURCE = "bdn:cache/kernels:v1"
OTHER_SOURCE = "bdn:cache/other:v1"
PINNED_V1 = "bdn:cache/kernels@b3:" + "1" * 64
PINNED_V2 = "bdn:cache/kernels@b3:" + "2" * 64
COMMITTED_DIGEST = "b3:" + "a" * 64
COMMITTED_DIGEST_2 = "b3:" + "b" * 64

READ_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8GTM"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
FRESH_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4Y"

READ_ATTACHMENT: dict[str, Any] = {
    "id": READ_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "pinned_source": PINNED_V1,
    "state": "READY",
}
REPINNED_READ_ATTACHMENT: dict[str, Any] = {
    **READ_ATTACHMENT,
    "revision": 3,
    "pinned_source": PINNED_V2,
}
WRITABLE_ATTACHMENT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "state": "READY",
    "mode": "writable",
}
FRESH_WRITABLE_ATTACHMENT: dict[str, Any] = {
    "id": FRESH_ID,
    "revision": 4,
    "source": SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels-fresh",
    "pinned_source": PINNED_V2,
    "state": "READY",
    "mode": "writable",
}
OTHER_SOURCE_ATTACHMENT: dict[str, Any] = {
    "id": "vol_01K4W8ZJ7P3Q9RXH2B6D5OTHER",
    "revision": 1,
    "source": OTHER_SOURCE,
    "target": "kernels",
    "path": "/bdn/mounts/kernels",
    "pinned_source": "bdn:cache/other@b3:" + "9" * 64,
    "state": "READY",
}
FILTERED_READ_ATTACHMENT: dict[str, Any] = {
    **READ_ATTACHMENT,
    "include": ["*.json"],
}

FORBIDDEN = Reply(
    403,
    {
        "code": "PERMISSION_DENIED",
        "message": "pod lacks write grant on namespace cache",
        "retryable": False,
    },
)
READ_FORBIDDEN = Reply(
    403,
    {
        "code": "FORBIDDEN",
        "message": "pod lacks read grant on namespace cache",
        "retryable": False,
    },
)
CLAIM_HELD = Reply(
    409,
    {
        "code": "CLAIM_HELD",
        "message": 'upload claim "v1" is held by another writer',
        "retryable": True,
        "retry_after_sec": 30,
    },
)
TARGET_IN_USE = Reply(
    409,
    {
        "code": "TARGET_IN_USE",
        "message": 'Hot Load target "kernels" is already in use',
        "retryable": False,
    },
)
COMMIT_IN_FLIGHT = Reply(
    409,
    {
        "code": "COMMIT_IN_FLIGHT",
        "message": "attachment has a commit in flight",
        "retryable": False,
        "retry_after_sec": 1,
    },
)
NOT_FOUND = Reply(
    404,
    {
        "code": "NOT_FOUND",
        "message": "attachment not found",
        "retryable": False,
    },
)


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


COMMITTED_V1 = write_block(
    "committed",
    committed={"digest": COMMITTED_DIGEST, "sequence": "1", "tags": ["v1"]},
)
COMMITTED_V2 = write_block(
    "committed",
    committed={"digest": COMMITTED_DIGEST_2, "sequence": "2", "tags": ["v1"]},
)
VERSION_V1 = CommittedVersion(digest=COMMITTED_DIGEST, sequence=1, tags=("v1",))
VERSION_V2 = CommittedVersion(digest=COMMITTED_DIGEST_2, sequence=2, tags=("v1",))

REF_MOVED_STRUCTURED = write_block(
    "failed",
    error={
        "code": "REF_MOVED",
        "message": 'tag "v1" moved since the mount seeded',
        "retryable": False,
    },
)
REF_MOVED_TEXT = write_block(
    "failed",
    error='REF_MOVED: tag "v1" moved since the mount seeded',
)


def sync_client(fake: FakeTransport, **kwargs: Any) -> HotLoadClient:
    kwargs.setdefault("retry_interval_sec", 0)
    return HotLoadClient(http_client_override=fake.sync_client(), **kwargs)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A monotonic clock advanced only by sleeps or test handlers."""
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sleep)
    return now


def test_open_writable_ok_and_close_detaches() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(204)])
    client = sync_client(fake)

    volume = SharedVolume.open(
        client,
        SOURCE,
        target="kernels",
        tag="v1",
        timeout_sec=30.0,
        durability="commit",
    )

    assert volume is not None
    assert volume.path == Path("/bdn/mounts/kernels")
    assert volume.writable is True
    assert volume.fallback_reason is None
    assert volume.attachment.id == WRITABLE_ID

    volume.close()
    volume.close()  # idempotent once detached

    attach_req, detach_req = fake.requests
    assert attach_req.method == "POST"
    assert attach_req.body == {
        "mode": "writable",
        "source": SOURCE,
        "target": "kernels",
        "tag": "v1",
        "if_missing": "empty",
        "durability": "commit",
    }
    assert detach_req.method == "DELETE"
    assert detach_req.path == f"/v1/hotload/volumes/{WRITABLE_ID}"


def test_open_403_falls_back_to_read_only(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeTransport(
        [
            FORBIDDEN,
            Reply(200, {"volumes": []}),
            Reply(202, READ_ATTACHMENT),
            Reply(204),
        ]
    )

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        volume = SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", timeout_sec=30.0
        )

    assert volume is not None
    assert volume.path == Path("/bdn/mounts/kernels")
    assert volume.writable is False
    assert volume.fallback_reason is not None
    assert "PERMISSION_DENIED" in volume.fallback_reason
    assert "falling back to read-only" in caplog.text

    volume.close()
    rw_req, list_req, ro_req, detach_req = fake.requests
    assert rw_req.body["mode"] == "writable"
    assert list_req.method == "GET"
    assert ro_req.body == {"source": SOURCE, "target": "kernels"}
    assert detach_req.method == "DELETE"
    assert detach_req.path == f"/v1/hotload/volumes/{READ_ID}"


def test_open_claim_held_falls_back_to_read_only(clock: list[float]) -> None:
    fake = FakeTransport(
        [CLAIM_HELD, Reply(200, {"volumes": []}), Reply(202, READ_ATTACHMENT)]
    )

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", timeout_sec=10.0
    )

    assert volume is not None
    assert volume.writable is False
    assert volume.fallback_reason is not None
    assert "CLAIM_HELD" in volume.fallback_reason
    assert clock[0] == 0.0
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0].body["mode"] == "writable"
    assert "mode" not in fake.requests[2].body


@pytest.mark.parametrize("fail_open", [True, False], ids=["fail-open", "raise"])
def test_open_both_refused_returns_none_with_reason_or_raises(
    fail_open: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport([FORBIDDEN, Reply(200, {"volumes": []}), READ_FORBIDDEN])
    client = sync_client(fake)

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        if fail_open:
            volume = SharedVolume.open(
                client, SOURCE, target="kernels", tag="v1", fail_open=True
            )
            assert volume is None
            assert "FORBIDDEN" in caplog.text
            assert "PERMISSION_DENIED" in caplog.text
        else:
            with pytest.raises(HotLoadAPIError) as raised:
                SharedVolume.open(
                    client, SOURCE, target="kernels", tag="v1", fail_open=False
                )
            assert raised.value.code == "FORBIDDEN"
            assert isinstance(raised.value.__cause__, HotLoadAPIError)
            assert raised.value.__cause__.code == "PERMISSION_DENIED"

    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]


def test_open_target_in_use_by_own_read_only_attachment_reuses_and_preserves_policy() -> (
    None
):
    watched = {**READ_ATTACHMENT, "update_policy": "watch"}
    repinned_watched = {**REPINNED_READ_ATTACHMENT, "update_policy": "watch"}
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [watched]}),
            Reply(202, repinned_watched),
        ]
    )

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with volume:
        assert volume.writable is False
        assert volume.path == Path("/bdn/mounts/kernels")
        assert volume.attachment.pinned_source == PINNED_V2
        assert volume.attachment.update_policy == "watch"
        assert volume.fallback_reason is not None
        assert "read-only" in volume.fallback_reason

    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0].body["mode"] == "writable"
    assert fake.requests[2].body == {
        "source": SOURCE,
        "target": "kernels",
        "update_policy": "watch",
    }


def test_open_repin_target_in_use_is_not_swallowed() -> None:
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [READ_ATTACHMENT]}),
            TARGET_IN_USE,
        ]
    )

    with pytest.raises(HotLoadAPIError) as raised:
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )

    assert raised.value.code == "TARGET_IN_USE"
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]


def test_open_target_in_use_by_own_writable_attachment_detaches_and_reattaches() -> (
    None
):
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(
                200,
                {
                    "volumes": [
                        {**WRITABLE_ATTACHMENT, "source": "bdn:Cache/Kernels:v1"}
                    ]
                },
            ),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
            Reply(204),
        ]
    )

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with volume:
        assert volume.writable is True
        assert volume.fallback_reason is None
        assert volume.attachment.id == FRESH_ID

    # Leftover writable mount is detached and re-attached cleanly; close() detaches the fresh one.
    assert [req.method for req in fake.requests] == [
        "POST",
        "GET",
        "DELETE",
        "POST",
        "DELETE",
    ]


@pytest.mark.parametrize(
    "existing",
    [OTHER_SOURCE_ATTACHMENT, FILTERED_READ_ATTACHMENT],
    ids=["other-source", "filtered-read"],
)
@pytest.mark.parametrize("fail_open", [True, False], ids=["fail-open", "raise"])
def test_open_target_in_use_by_other_source_or_filtered_leaves_it_untouched(
    existing: dict[str, Any], fail_open: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport([TARGET_IN_USE, Reply(200, {"volumes": [existing]})])
    client = sync_client(fake)

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        if fail_open:
            volume = SharedVolume.open(
                client, SOURCE, target="kernels", tag="v1", fail_open=True
            )
            assert volume is None
            assert "TARGET_IN_USE" in caplog.text
        else:
            with pytest.raises(HotLoadAPIError) as raised:
                SharedVolume.open(
                    client, SOURCE, target="kernels", tag="v1", fail_open=False
                )
            assert raised.value.code == "TARGET_IN_USE"

    assert [req.method for req in fake.requests] == ["POST", "GET"]


def test_open_repin_explicit_refusal_is_not_masked_by_existing_attachment() -> None:
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [READ_ATTACHMENT]}),
            READ_FORBIDDEN,
        ]
    )

    with pytest.raises(HotLoadAPIError) as raised:
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )

    assert raised.value.code == "FORBIDDEN"
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]


def test_open_adopts_matching_ready_attachment_within_timeout_budget(
    clock: list[float],
) -> None:
    seen_timeouts: list[tuple[str, float, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeout = request.extensions["timeout"]
        seen_timeouts.append((request.method, timeout["read"], timeout["connect"]))
        if request.method == "POST":
            clock[0] += timeout["read"]
            raise httpx.ReadTimeout("lost attach response")
        clock[0] += 0.5
        return httpx.Response(200, json={"volumes": [WRITABLE_ATTACHMENT]})

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=600)

    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", timeout_sec=10.0, fail_open=False
    )

    assert volume is not None
    assert volume.writable is True
    assert volume.attachment.id == WRITABLE_ID
    # Total elapsed time stays strictly within timeout_sec=10.0.
    assert clock[0] <= 10.0
    assert seen_timeouts == [
        ("POST", 8.0, 5.0),
        ("GET", 2.0, 2.0),
    ]


def test_open_repin_timeout_does_not_adopt_unrepinned_mount() -> None:
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [READ_ATTACHMENT]}),
            Reply(error=httpx.ReadTimeout("re-pin timed out")),
            Reply(200, {"volumes": [READ_ATTACHMENT]}),
        ]
    )

    with pytest.raises(HotLoadTimeoutError):
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )

    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]


def test_open_timeout_does_not_adopt_non_matching_or_failed_attachment() -> None:
    failed = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    fake = FakeTransport(
        [
            Reply(error=httpx.ReadTimeout("lost response")),
            Reply(200, {"volumes": [failed]}),
        ]
    )

    with pytest.raises(HotLoadTimeoutError):
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )


def test_open_failed_attach_cleans_up_leaked_attachment() -> None:
    failed = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    fake = FakeTransport([Reply(202, failed), Reply(204)])

    with pytest.raises(HotLoadAttachError) as raised:
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )

    assert raised.value.attachment.id == WRITABLE_ID
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
    ]


def test_commit_ok_applies_changes_and_publishes_default_tag() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(202, COMMITTED_V1)])
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    seen: list[Path] = []

    def apply_changes(mount: Path) -> bool:
        seen.append(mount)
        return True

    version = volume.commit(apply_changes)

    assert version == VERSION_V1
    assert seen == [Path("/bdn/mounts/kernels")]
    assert fake.requests[1].path == f"/v1/hotload/volumes/{WRITABLE_ID}:commit"
    assert fake.requests[1].body == {"tags": ["v1"], "update_head": False}


def test_commit_nothing_changed_skips_commit_request() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    assert volume.commit(lambda _: False) is None
    assert len(fake.requests) == 1


def test_commit_on_read_only_volume_returns_none_without_calling_callback() -> None:
    fake = FakeTransport(
        [FORBIDDEN, Reply(200, {"volumes": []}), Reply(202, READ_ATTACHMENT)]
    )
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    called = False

    def apply_changes(_: Path) -> bool:
        nonlocal called
        called = True
        return True

    assert volume.commit(apply_changes) is None
    assert called is False
    assert len(fake.requests) == 3


@pytest.mark.parametrize(
    "ref_moved_reply",
    [REF_MOVED_STRUCTURED, REF_MOVED_TEXT],
    ids=["structured-code", "legacy-text"],
)
def test_commit_ref_moved_reattaches_reapplies_and_commits(
    ref_moved_reply: dict[str, Any],
) -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, ref_moved_reply),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
            Reply(202, COMMITTED_V2),
            Reply(204),
        ]
    )
    seen_paths: list[Path] = []

    def apply_changes(mount: Path) -> bool:
        seen_paths.append(mount)
        return True

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with volume:
        version = volume.commit(apply_changes, timeout_sec=60.0)
        assert version == VERSION_V2
        assert volume.attachment.id == FRESH_ID
        assert volume.path == Path("/bdn/mounts/kernels-fresh")

    assert seen_paths == [
        Path("/bdn/mounts/kernels"),
        Path("/bdn/mounts/kernels-fresh"),
    ]
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{WRITABLE_ID}:commit"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{FRESH_ID}:commit"),
        ("DELETE", f"/v1/hotload/volumes/{FRESH_ID}"),
    ]


def test_commit_ref_moved_skips_retry_when_expect_is_given() -> None:
    fake = FakeTransport(
        [Reply(202, WRITABLE_ATTACHMENT), Reply(202, REF_MOVED_STRUCTURED)]
    )
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    with pytest.raises(HotLoadCommitError) as raised:
        volume.commit(lambda _: True, expect={"v1": COMMITTED_DIGEST})

    assert raised.value.code == "REF_MOVED"
    assert [req.method for req in fake.requests] == ["POST", "POST"]


@pytest.mark.parametrize("fail_open", [True, False], ids=["fail-open", "raise"])
def test_commit_ref_moved_twice_gives_up_cleanly(
    fail_open: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, REF_MOVED_STRUCTURED),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
            Reply(202, REF_MOVED_STRUCTURED),
        ]
    )
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=fail_open
    )
    assert volume is not None
    calls: list[Path] = []

    def apply_changes(mount: Path) -> bool:
        calls.append(mount)
        return True

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        if fail_open:
            assert volume.commit(apply_changes) is None
            assert "REF_MOVED" in caplog.text
        else:
            with pytest.raises(HotLoadCommitError) as raised:
                volume.commit(apply_changes)
            assert raised.value.code == "REF_MOVED"

    assert len(calls) == 2
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{WRITABLE_ID}:commit"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{FRESH_ID}:commit"),
    ]


def test_commit_ref_moved_skips_second_commit_when_reapply_has_no_changes() -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, REF_MOVED_STRUCTURED),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
        ]
    )
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    outcomes = iter([True, False])

    assert volume.commit(lambda _: next(outcomes)) is None
    assert [req.method for req in fake.requests] == ["POST", "POST", "DELETE", "POST"]


def test_commit_ref_moved_detaches_fresh_mount_if_closed_concurrently() -> None:
    seen: list[tuple[str, str]] = []
    volume_holder: list[SharedVolume] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            if len(seen) == 1:
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            # Simulate close() racing in while fresh attach is in flight.
            volume_holder[0].close(timeout_sec=0.05)
            return httpx.Response(202, json=FRESH_WRITABLE_ATTACHMENT)
        if request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        return httpx.Response(204)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client)
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    volume_holder.append(volume)

    with pytest.raises(HotLoadError, match="closed"):
        volume.commit(lambda _: True)

    assert seen == [
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{WRITABLE_ID}:commit"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{FRESH_ID}"),
    ]


def test_open_respects_one_overall_deadline_and_clamps_connect_timeout(
    clock: list[float],
) -> None:
    seen: list[tuple[float, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeout = request.extensions["timeout"]
        seen.append((timeout["read"], timeout["connect"]))
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": []})
        if len(seen) == 1:
            clock[0] += 8.0
            return httpx.Response(403, json=FORBIDDEN.body)
        return httpx.Response(202, json=READ_ATTACHMENT)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=600)

    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", timeout_sec=10.0, fail_open=False
    )

    assert volume is not None
    assert volume.writable is False
    assert seen == [
        (8.0, 5.0),
        (pytest.approx(2.0), pytest.approx(2.0)),
        (pytest.approx(1.6), pytest.approx(1.6)),
    ]


def test_open_does_not_start_fallback_or_adopt_after_deadline_expires(
    clock: list[float],
) -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        clock[0] += 10.0
        return httpx.Response(403, json=FORBIDDEN.body)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=600)

    assert (
        SharedVolume.open(
            client, SOURCE, target="kernels", tag="v1", timeout_sec=10.0, fail_open=True
        )
        is None
    )
    assert requests == 1


def test_commit_does_not_reattach_past_deadline(clock: list[float]) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith(":commit"):
            clock[0] += 10.0
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        return httpx.Response(202, json=WRITABLE_ATTACHMENT)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=600)
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", timeout_sec=30.0, fail_open=False
    )
    assert volume is not None

    with pytest.raises(HotLoadTimeoutError):
        volume.commit(lambda _: True, timeout_sec=10.0)

    assert seen == [
        "POST /v1/hotload/volumes",
        f"POST /v1/hotload/volumes/{WRITABLE_ID}:commit",
    ]


def test_close_retries_detach_on_commit_in_flight_within_deadline(
    clock: list[float],
) -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            COMMIT_IN_FLIGHT,
            COMMIT_IN_FLIGHT,
            Reply(204),
        ]
    )
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    volume.close(timeout_sec=5.0)

    assert clock[0] == 2.0
    assert [req.method for req in fake.requests] == [
        "POST",
        "DELETE",
        "DELETE",
        "DELETE",
    ]


def test_close_uses_short_default_timeout_and_allows_retry_after_failure(
    clock: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport(
        [Reply(202, WRITABLE_ATTACHMENT)] + [COMMIT_IN_FLIGHT] * 11 + [Reply(204)]
    )
    client = sync_client(fake, request_timeout_sec=600.0)
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    # Default close timeout is bounded to 10s, not client's 600s.
    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        volume.close()
    assert clock[0] == 9.0
    assert "COMMIT_IN_FLIGHT" in caplog.text

    # Calling close() again retries because the attachment was not yet detached.
    volume.close(timeout_sec=5.0)
    assert clock[0] == 10.0
    deletes_after_retry = sum(1 for r in fake.requests if r.method == "DELETE")
    assert deletes_after_retry == 12

    # Once detached, another close() is a no-op.
    volume.close()
    assert sum(1 for r in fake.requests if r.method == "DELETE") == 12


def test_close_floors_zero_retry_after_to_avoid_busy_spin(clock: list[float]) -> None:
    zero_wait = Reply(409, {**COMMIT_IN_FLIGHT.body, "retry_after_sec": 0})
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), zero_wait])
    volume = SharedVolume.open(
        sync_client(fake, retry_interval_sec=0),
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
    )
    assert volume is not None

    volume.close(timeout_sec=0.35)

    assert clock[0] == pytest.approx(0.3)
    assert [req.method for req in fake.requests] == [
        "POST",
        "DELETE",
        "DELETE",
        "DELETE",
        "DELETE",
    ]


def test_close_treats_not_found_as_detached(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), NOT_FOUND])
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        volume.close()

    assert caplog.records == []


def test_open_read_only_directly_and_reusing_without_taking_ownership() -> None:
    direct = FakeTransport([Reply(202, READ_ATTACHMENT), Reply(204)])
    vol = SharedVolume.open(
        sync_client(direct), SOURCE, target="kernels", writable=False, fail_open=False
    )
    assert vol is not None
    with vol:
        assert vol.writable is False
        assert vol.fallback_reason is None
    assert [req.method for req in direct.requests] == ["POST", "DELETE"]
    assert direct.requests[0].body == {"source": SOURCE, "target": "kernels"}

    for existing in (READ_ATTACHMENT, WRITABLE_ATTACHMENT):
        reused = FakeTransport([TARGET_IN_USE, Reply(200, {"volumes": [existing]})])
        vol2 = SharedVolume.open(
            sync_client(reused),
            SOURCE,
            target="kernels",
            writable=False,
            fail_open=False,
        )
        assert vol2 is not None
        with vol2:
            assert vol2.writable is False
            assert vol2.attachment.id == existing["id"]
        assert [req.method for req in reused.requests] == ["POST", "GET"]


def test_open_and_commit_validate_arguments() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])
    client = sync_client(fake)

    with pytest.raises(ValueError, match="timeout_sec"):
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1", timeout_sec=0)

    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with pytest.raises(TypeError, match="tags"):
        volume.commit(lambda _: True, tags="v1")
    with pytest.raises(ValueError, match="timeout_sec"):
        volume.commit(lambda _: True, timeout_sec=-1)
    with pytest.raises(ValueError, match="poll_interval_sec"):
        volume.commit(lambda _: True, poll_interval_sec=0)
    with pytest.raises(ValueError, match="poll_interval_sec"):
        volume.close(poll_interval_sec=0)
    assert volume.attachment.mode is AttachmentMode.WRITABLE


def test_hotload_import_does_not_import_volumes_dependencies() -> None:
    code = (
        "import sys, baseten.bdn.hotload; "
        "forbidden = ['baseten.bdn.volumes', 'baseten.client', 'blake3', 'backports.zstd']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_open_claim_held_falls_back_immediately_without_retrying(
    clock: list[float],
) -> None:
    short_claim = Reply(409, {**CLAIM_HELD.body, "retry_after_sec": 1})
    fake = FakeTransport(
        [short_claim, Reply(200, {"volumes": []}), Reply(202, READ_ATTACHMENT)]
    )

    # Even with max_retries=2 and a large timeout, CLAIM_HELD falls back without sleeping.
    volume = SharedVolume.open(
        sync_client(fake, max_retries=2),
        SOURCE,
        target="kernels",
        tag="v1",
        timeout_sec=60.0,
    )

    assert volume is not None
    assert volume.writable is False
    assert clock[0] == 0.0
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0].body["mode"] == "writable"
    assert "mode" not in fake.requests[2].body


def test_open_and_commit_raise_by_default() -> None:
    fake_open = FakeTransport([FORBIDDEN, Reply(200, {"volumes": []}), READ_FORBIDDEN])
    with pytest.raises(HotLoadAPIError) as raised:
        SharedVolume.open(sync_client(fake_open), SOURCE, target="kernels", tag="v1")
    assert raised.value.code == "FORBIDDEN"

    failed_commit = write_block("failed", error="quota exceeded")
    fake_commit = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, failed_commit),
            Reply(202, failed_commit),
        ]
    )
    vol = SharedVolume.open(
        sync_client(fake_commit), SOURCE, target="kernels", tag="v1"
    )
    assert vol is not None
    with pytest.raises(HotLoadCommitError):
        vol.commit(lambda _: True)
    assert vol.commit(lambda _: True, fail_open=True) is None


def test_fail_open_surfaces_errors_to_on_error_callback(clock: list[float]) -> None:
    open_errors: list[HotLoadError] = []
    fake_open = FakeTransport([FORBIDDEN, Reply(200, {"volumes": []}), READ_FORBIDDEN])
    assert (
        SharedVolume.open(
            sync_client(fake_open),
            SOURCE,
            target="kernels",
            tag="v1",
            fail_open=True,
            on_error=open_errors.append,
        )
        is None
    )
    assert len(open_errors) == 1
    assert isinstance(open_errors[0], HotLoadAPIError)
    assert open_errors[0].code == "FORBIDDEN"

    # Also invoked on commit failure and best-effort close failure.
    op_errors: list[HotLoadError] = []
    fake_ops = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, write_block("failed", error="quota exceeded")),
            COMMIT_IN_FLIGHT,
        ]
    )
    vol = SharedVolume.open(
        sync_client(fake_ops),
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=True,
        on_error=op_errors.append,
    )
    assert vol is not None
    assert vol.commit(lambda _: True) is None
    vol.close(timeout_sec=0.5)
    assert len(op_errors) == 2
    assert isinstance(op_errors[0], HotLoadCommitError)
    assert isinstance(op_errors[1], HotLoadAPIError)


def test_commit_and_close_respect_poll_interval_and_cancel(
    clock: list[float],
) -> None:
    cancel = threading.Event()
    committing = write_block("committing")
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=committing)
        if request.method == "GET":
            polls += 1
            if polls == 2:
                cancel.set()
            return httpx.Response(
                200, json={**WRITABLE_ATTACHMENT, "write": committing}
            )
        return httpx.Response(
            409,
            json={"code": "COMMIT_IN_FLIGHT", "message": "busy", "retryable": False},
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, retry_interval_sec=0)
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        client,
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=True,
        on_error=errors.append,
    )
    assert volume is not None

    assert (
        volume.commit(
            lambda _: True, timeout_sec=30.0, poll_interval_sec=0.01, cancel=cancel
        )
        is None
    )
    assert polls == 2
    assert len(errors) == 1 and "cancelled" in str(errors[0])

    # close() respects poll_interval_sec and callable cancel.
    calls = 0

    def stop_after_two() -> bool:
        return calls >= 2

    def close_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        calls += 1
        return httpx.Response(
            409,
            json={"code": "COMMIT_IN_FLIGHT", "message": "busy", "retryable": False},
        )

    close_client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(close_handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    fake_vol = SharedVolume.open(
        close_client, SOURCE, target="kernels", tag="v1", fail_open=True
    )
    assert fake_vol is not None
    clock[0] = 0.0
    fake_vol.close(timeout_sec=5.0, poll_interval_sec=0.05, cancel=stop_after_two)
    assert calls == 2
    assert clock[0] == pytest.approx(0.05)


def test_concurrent_commits_serialize_ref_moved_reattach_and_close_detaches_fresh() -> (
    None
):
    t1_in_apply = threading.Event()
    t2_started = threading.Event()
    t2_in_apply = threading.Event()
    fresh_committed = threading.Event()
    lock = threading.Lock()
    state = {"deletes_old": 0, "attaches": 0, "deletes_fresh": 0}
    seen_paths: dict[str, list[Path]] = {"t1": [], "t2": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/hotload/volumes":
            with lock:
                state["attaches"] += 1
                n = state["attaches"]
            if n == 1:
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            if n == 2:
                return httpx.Response(202, json=FRESH_WRITABLE_ATTACHMENT)
            return httpx.Response(409, json=TARGET_IN_USE.body)
        if (
            request.method == "POST"
            and path == f"/v1/hotload/volumes/{WRITABLE_ID}:commit"
        ):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if request.method == "DELETE" and path == f"/v1/hotload/volumes/{WRITABLE_ID}":
            with lock:
                state["deletes_old"] += 1
                n = state["deletes_old"]
            if n == 1:
                return httpx.Response(204)
            # Stale detach completes after T1 has installed fresh on the volume.
            fresh_committed.wait(timeout=1.0)
            return httpx.Response(404, json=NOT_FOUND.body)
        if (
            request.method == "POST"
            and path == f"/v1/hotload/volumes/{FRESH_ID}:commit"
        ):
            fresh_committed.set()
            return httpx.Response(202, json=COMMITTED_V2)
        if request.method == "DELETE" and path == f"/v1/hotload/volumes/{FRESH_ID}":
            with lock:
                state["deletes_fresh"] += 1
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {path}")

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, retry_interval_sec=0)
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    def apply1(mount: Path) -> bool:
        seen_paths["t1"].append(mount)
        if len(seen_paths["t1"]) == 1:
            t1_in_apply.set()
            t2_started.wait(timeout=2.0)
            t2_in_apply.wait(timeout=0.05)
        return True

    def apply2(mount: Path) -> bool:
        t2_in_apply.set()
        seen_paths["t2"].append(mount)
        return True

    results: list[CommittedVersion | None] = []
    errors: list[HotLoadError] = []

    def run(fn: Any) -> None:
        try:
            results.append(fn())
        except HotLoadError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run, args=(lambda: volume.commit(apply1),))
    t1.start()
    assert t1_in_apply.wait(timeout=2.0)
    t2 = threading.Thread(
        target=run,
        args=(lambda: (t2_started.set(), volume.commit(apply2))[1],),
    )
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    volume.close()

    assert state["deletes_fresh"] == 1
    assert errors == []
    assert results == [VERSION_V2, VERSION_V2]
    assert seen_paths["t2"] == [Path("/bdn/mounts/kernels-fresh")]


def test_commit_waiting_on_another_commit_honours_its_timeout() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(202, COMMITTED_V1)])
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    in_apply = threading.Event()
    release_apply = threading.Event()

    def slow_apply(_: Path) -> bool:
        in_apply.set()
        release_apply.wait(timeout=5.0)
        return True

    t1 = threading.Thread(target=lambda: volume.commit(slow_apply))
    t1.start()
    assert in_apply.wait(timeout=2.0)

    start = time.monotonic()
    try:
        with pytest.raises(HotLoadTimeoutError, match="waiting for another commit"):
            volume.commit(lambda _: True, timeout_sec=0.15)
    finally:
        release_apply.set()
        t1.join(timeout=5.0)

    assert time.monotonic() - start < 1.0


def test_open_repin_failed_attachment_does_not_detach_unowned_mount() -> None:
    failed_repin = {**READ_ATTACHMENT, "state": "FAILED"}
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [READ_ATTACHMENT]}),
            Reply(202, failed_repin),
            Reply(204),
        ]
    )

    with pytest.raises(HotLoadAttachError) as raised:
        SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
        )

    assert raised.value.attachment.id == READ_ID
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("GET", "/v1/hotload/volumes"),
        ("POST", "/v1/hotload/volumes"),
    ]


def test_close_waits_for_concurrent_ref_moved_reattach_and_detaches_fresh() -> None:
    in_reattach = threading.Event()
    release_reattach = threading.Event()
    close_done = threading.Event()
    events: list[str] = []
    attaches = 0
    deletes_fresh = 0
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attaches, deletes_fresh
        path = request.url.path
        if request.method == "POST" and path == "/v1/hotload/volumes":
            with lock:
                attaches += 1
                n = attaches
            if n == 1:
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            in_reattach.set()
            assert release_reattach.wait(timeout=2.0)
            events.append("reattach_returned")
            return httpx.Response(202, json=FRESH_WRITABLE_ATTACHMENT)
        if (
            request.method == "POST"
            and path == f"/v1/hotload/volumes/{WRITABLE_ID}:commit"
        ):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if (
            request.method == "POST"
            and path == f"/v1/hotload/volumes/{FRESH_ID}:commit"
        ):
            events.append("fresh_committed")
            return httpx.Response(202, json=COMMITTED_V2)
        if request.method == "DELETE" and path == f"/v1/hotload/volumes/{WRITABLE_ID}":
            return httpx.Response(204)
        if request.method == "DELETE" and path == f"/v1/hotload/volumes/{FRESH_ID}":
            with lock:
                deletes_fresh += 1
            events.append("delete_fresh")
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    commit_results: list[CommittedVersion | None] = []

    def run_commit() -> None:
        commit_results.append(volume.commit(lambda _: True))

    def run_close() -> None:
        volume.close(timeout_sec=5.0)
        events.append("close_returned")
        close_done.set()

    t_commit = threading.Thread(target=run_commit)
    t_commit.start()
    assert in_reattach.wait(timeout=2.0)

    t_close = threading.Thread(target=run_close)
    t_close.start()
    try:
        # close() must wait for the in-flight re-attach rather than returning early.
        assert not close_done.wait(timeout=0.05)
    finally:
        release_reattach.set()
        t_commit.join(timeout=5.0)
        t_close.join(timeout=5.0)

    assert close_done.is_set()
    assert deletes_fresh == 1
    assert commit_results == [VERSION_V2]
    assert events == [
        "reattach_returned",
        "fresh_committed",
        "delete_fresh",
        "close_returned",
    ]


def test_commit_waiting_on_commit_lock_honours_cancel() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(202, COMMITTED_V1)])
    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    in_apply = threading.Event()
    release_apply = threading.Event()

    def slow_apply(_: Path) -> bool:
        in_apply.set()
        release_apply.wait(timeout=5.0)
        return True

    t1 = threading.Thread(target=lambda: volume.commit(slow_apply))
    t1.start()
    assert in_apply.wait(timeout=2.0)

    cancel = threading.Event()
    timer = threading.Timer(0.05, cancel.set)
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(HotLoadTimeoutError, match="cancelled"):
            volume.commit(lambda _: True, timeout_sec=2.0, cancel=cancel)
    finally:
        timer.cancel()
        release_apply.set()
        t1.join(timeout=5.0)

    assert time.monotonic() - start < 0.8


def test_open_default_fail_open_false_usable_as_context_manager() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(204)])
    with SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1"
    ) as vol:
        assert vol.writable is True
    assert [req.method for req in fake.requests] == ["POST", "DELETE"]


def test_shared_volume_rejects_nan_timeouts_and_poll_intervals() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])
    client = sync_client(fake)
    nan = float("nan")

    with pytest.raises(ValueError, match="timeout_sec"):
        SharedVolume.open(client, SOURCE, target="kernels", tag="v1", timeout_sec=nan)

    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with pytest.raises(ValueError, match="timeout_sec"):
        volume.commit(lambda _: True, timeout_sec=nan)
    with pytest.raises(ValueError, match="poll_interval_sec"):
        volume.commit(lambda _: True, poll_interval_sec=nan)
    with pytest.raises(ValueError, match="timeout_sec"):
        volume.close(timeout_sec=nan)
    with pytest.raises(ValueError, match="poll_interval_sec"):
        volume.close(poll_interval_sec=nan)


@pytest.mark.parametrize("changed", [True, False], ids=["changed", "unchanged"])
def test_close_from_apply_changes_returns_immediately_and_commit_detaches(
    changed: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(204)])
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        sync_client(fake),
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=errors.append,
    )
    assert volume is not None

    def apply_changes(_: Path) -> bool:
        volume.close(timeout_sec=0.5)
        return changed

    start = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"):
        if changed:
            with pytest.raises(HotLoadError, match="closed"):
                volume.commit(apply_changes, timeout_sec=0.3)
        else:
            assert volume.commit(apply_changes, timeout_sec=0.3) is None

    assert time.monotonic() - start < 0.25
    assert errors == []
    assert caplog.records == []
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
    ]

    volume.close()
    assert len(fake.requests) == 2


def test_close_from_ref_moved_reapply_stops_and_detaches_fresh(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, REF_MOVED_STRUCTURED),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
            Reply(204),
        ]
    )
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        sync_client(fake),
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=errors.append,
    )
    assert volume is not None
    calls = 0

    def apply_changes(_: Path) -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            volume.close(timeout_sec=0.5)
        return True

    start = time.monotonic()
    with (
        caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"),
        pytest.raises(HotLoadError, match="closed"),
    ):
        volume.commit(apply_changes, timeout_sec=0.3)

    assert time.monotonic() - start < 0.25
    assert errors == []
    assert caplog.records == []
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{WRITABLE_ID}:commit"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{FRESH_ID}"),
    ]


@pytest.mark.parametrize("kind", ["detached", "unowned"])
def test_close_on_detached_or_unowned_skips_commit_lock_and_cancel(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    errors: list[HotLoadError] = []
    if kind == "detached":
        fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(204)])
        volume = SharedVolume.open(
            sync_client(fake),
            SOURCE,
            target="kernels",
            tag="v1",
            fail_open=False,
            on_error=errors.append,
        )
        assert volume is not None
        volume.close()
    else:
        fake = FakeTransport(
            [TARGET_IN_USE, Reply(200, {"volumes": [READ_ATTACHMENT]})]
        )
        volume = SharedVolume.open(
            sync_client(fake),
            SOURCE,
            target="kernels",
            writable=False,
            fail_open=False,
            on_error=errors.append,
        )
        assert volume is not None

    before = len(fake.requests)
    cancelled = threading.Event()
    cancelled.set()

    with (
        volume._commit_lock,
        caplog.at_level(logging.WARNING, logger="baseten.bdn.hotload"),
    ):
        start = time.monotonic()
        volume.close(timeout_sec=0.5, cancel=cancelled)
        volume.close(timeout_sec=0.5)
        elapsed = time.monotonic() - start

    assert elapsed < 0.25
    assert errors == []
    assert caplog.records == []
    assert len(fake.requests) == before


def test_shared_volume_cannot_be_constructed_directly() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])
    client = sync_client(fake)
    vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    ctor: Any = SharedVolume

    with pytest.raises(TypeError):
        ctor(
            client,
            SOURCE,
            "kernels",
            vol.attachment,
            True,
            None,
            False,
            True,
            {"tag": "v1"},
        )
    with pytest.raises(TypeError, match="SharedVolume.open"):
        SharedVolume(
            _token=object(),
            client=client,
            source=SOURCE,
            target="kernels",
            att=vol.attachment,
            writable=True,
            fallback_reason=None,
            fail_open=False,
            owns=True,
            write_kwargs={"tag": "v1"},
        )


def test_commit_timeout_after_close_still_detaches_within_cleanup_budget(
    clock: list[float],
) -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), Reply(204)])
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        sync_client(fake),
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=errors.append,
    )
    assert volume is not None

    def overrun_and_close(_: Path) -> bool:
        volume.close(timeout_sec=0.5)
        clock[0] += 5.0
        return True

    with pytest.raises(HotLoadError, match="closed"):
        volume.commit(overrun_and_close, timeout_sec=1.0)

    assert errors == []
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
    ]

    volume.close()
    assert len(fake.requests) == 2


def test_close_honours_explicit_poll_interval_below_retry_interval(
    clock: list[float],
) -> None:
    busy = Reply(
        409,
        {
            "code": "COMMIT_IN_FLIGHT",
            "message": "attachment has a commit in flight",
            "retryable": False,
        },
    )
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT), busy, busy, Reply(204)])
    # Use the default retry_interval_sec (0.1s), larger than poll_interval_sec (0.02s).
    client = HotLoadClient(http_client_override=fake.sync_client())
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    volume.close(timeout_sec=5.0, poll_interval_sec=0.02)

    assert clock[0] == pytest.approx(0.04)
    assert [req.method for req in fake.requests] == [
        "POST",
        "DELETE",
        "DELETE",
        "DELETE",
    ]


def test_open_repin_unconfirmed_watch_warns_at_caller() -> None:
    watched = {**READ_ATTACHMENT, "update_policy": "watch"}
    unconfirmed = {**REPINNED_READ_ATTACHMENT, "update_policy": "pinned"}
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [watched]}),
            Reply(202, unconfirmed),
        ]
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = inspect.currentframe()
        assert frame is not None
        open_line = frame.f_lineno + 1
        volume = SharedVolume.open(
            sync_client(fake), SOURCE, target="kernels", tag="v1"
        )

    assert volume is not None
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert "watching was not confirmed" in str(caught[0].message)
    assert caught[0].filename == __file__
    assert caught[0].lineno == open_line


if sys.platform != "win32":

    class _ThreadingUnixHTTPServer(
        socketserver.ThreadingMixIn, socketserver.UnixStreamServer
    ):
        daemon_threads = True
        allow_reuse_address = True


def test_unix_socket_shared_volume_round_trip(
    hotload_socket: Path, tmp_path: Path
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    sock_path = hotload_socket
    mount_dir = tmp_path / "mount"
    mount_dir.mkdir()
    att = {**WRITABLE_ATTACHMENT, "path": str(mount_dir)}
    seen: list[tuple[str, str]] = []

    class DaemonHandler(http.server.BaseHTTPRequestHandler):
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
            seen.append(("POST", self.path))
            if self.path == "/v1/hotload/volumes":
                self._send_json(202, att)
            elif self.path == f"/v1/hotload/volumes/{WRITABLE_ID}:commit":
                self._send_json(202, write_block("committing"))
            else:
                self._send_json(404, NOT_FOUND.body)

        def do_GET(self) -> None:
            seen.append(("GET", self.path))
            if self.path == f"/v1/hotload/volumes/{WRITABLE_ID}":
                self._send_json(200, {**att, "write": COMMITTED_V1})
            else:
                self._send_json(404, NOT_FOUND.body)

        def do_DELETE(self) -> None:
            seen.append(("DELETE", self.path))
            self._send_json(204)

    server = _ThreadingUnixHTTPServer(str(sock_path), DaemonHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with (
            HotLoadClient(socket_path=sock_path, request_timeout_sec=5.0) as client,
            SharedVolume.open(client, SOURCE, target="kernels", tag="v1") as vol,
        ):
            assert vol.writable is True
            assert vol.path == mount_dir

            def write_file(path: Path) -> bool:
                (path / "weights.bin").write_bytes(b"ok")
                return True

            version = vol.commit(write_file, poll_interval_sec=0.01)
            assert version == VERSION_V1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert (mount_dir / "weights.bin").read_bytes() == b"ok"
    assert seen == [
        ("POST", "/v1/hotload/volumes"),
        ("POST", f"/v1/hotload/volumes/{WRITABLE_ID}:commit"),
        ("GET", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
    ]


def test_open_target_in_use_detaches_matching_failed_attachment_and_retries_once() -> (
    None
):
    failed = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [failed]}),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
        ]
    )

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )

    assert volume is not None
    assert volume.writable is True
    assert volume.attachment.id == FRESH_ID
    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("GET", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
    ]

    # Retries at most once if TARGET_IN_USE persists.
    stuck = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [failed]}),
            Reply(204),
            TARGET_IN_USE,
            Reply(200, {"volumes": [failed]}),
        ]
    )
    with pytest.raises(HotLoadAPIError) as raised:
        SharedVolume.open(
            sync_client(stuck), SOURCE, target="kernels", tag="v1", fail_open=False
        )
    assert raised.value.code == "TARGET_IN_USE"
    assert [req.method for req in stuck.requests] == ["POST", "GET", "DELETE", "POST"]

    # Foreign FAILED attachment is never detached.
    foreign_failed = {**OTHER_SOURCE_ATTACHMENT, "state": "FAILED"}
    foreign = FakeTransport([TARGET_IN_USE, Reply(200, {"volumes": [foreign_failed]})])
    with pytest.raises(HotLoadAPIError) as raised_foreign:
        SharedVolume.open(
            sync_client(foreign), SOURCE, target="kernels", tag="v1", fail_open=False
        )
    assert raised_foreign.value.code == "TARGET_IN_USE"
    assert [req.method for req in foreign.requests] == ["POST", "GET"]


def test_open_target_in_use_detaches_leftover_ready_writable_and_reattaches() -> None:
    stale_writable = {**WRITABLE_ATTACHMENT, "source": "bdn:Cache/Kernels:v1"}
    fake = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [stale_writable]}),
            Reply(204),
            Reply(202, FRESH_WRITABLE_ATTACHMENT),
            Reply(204),
        ]
    )

    volume = SharedVolume.open(
        sync_client(fake), SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None
    with volume:
        assert volume.writable is True
        assert volume.fallback_reason is None
        assert volume.attachment.id == FRESH_ID

    assert [(req.method, req.path) for req in fake.requests] == [
        ("POST", "/v1/hotload/volumes"),
        ("GET", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{WRITABLE_ID}"),
        ("POST", "/v1/hotload/volumes"),
        ("DELETE", f"/v1/hotload/volumes/{FRESH_ID}"),
    ]


@pytest.mark.parametrize("code", ["COMMIT_IN_FLIGHT", "DISCARD_INCOMPLETE"])
@pytest.mark.parametrize("retryable", [True, False], ids=["retryable", "non-retryable"])
def test_close_retries_commit_in_flight_and_discard_incomplete_using_detach_backoff(
    code: str, retryable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    busy = Reply(
        409,
        {
            "code": code,
            "message": f"detach blocked: {code}",
            "retryable": retryable,
        },
    )
    fake = FakeTransport(
        [Reply(202, WRITABLE_ATTACHMENT), busy, busy, busy, Reply(204)]
    )
    client = HotLoadClient(
        http_client_override=fake.sync_client(),
        max_retries=2,
        retry_interval_sec=0.1,
    )
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", on_error=errors.append
    )
    volume.close(timeout_sec=5.0, poll_interval_sec=0.02)

    assert errors == []
    assert sleeps == [pytest.approx(0.02), pytest.approx(0.02), pytest.approx(0.02)]
    assert sum(1 for req in fake.requests if req.method == "DELETE") == 4

    # retry_after_sec=0 must still honour the detach floor rather than busy-spinning.
    sleeps.clear()
    zero_busy = Reply(409, {**busy.body, "retry_after_sec": 0})
    fake_zero = FakeTransport(
        [Reply(202, WRITABLE_ATTACHMENT), zero_busy, zero_busy, Reply(204)]
    )
    client_zero = HotLoadClient(
        http_client_override=fake_zero.sync_client(),
        max_retries=2,
        retry_interval_sec=0.0,
    )
    volume_zero = SharedVolume.open(
        client_zero, SOURCE, target="kernels", tag="v1", on_error=errors.append
    )
    volume_zero.close(timeout_sec=5.0)

    assert errors == []
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.1)]


@pytest.mark.parametrize(
    "refusal", [FORBIDDEN, CLAIM_HELD], ids=["forbidden", "claim-held"]
)
def test_open_fallback_preserves_existing_watched_ro_mount_without_taking_ownership(
    refusal: Reply,
) -> None:
    existing_ro: dict[str, Any] = {**READ_ATTACHMENT, "update_policy": "watch"}
    seen: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST":
            if body and body.get("mode") == "writable":
                return httpx.Response(refusal.status_code, json=refusal.body)
            # Real daemon contract: read POST on an existing unfiltered RO mount
            # moves it in place and defaults omitted update_policy to "pinned".
            moved = {
                **existing_ro,
                "revision": existing_ro["revision"] + 1,
                "update_policy": body.get("update_policy", "pinned")
                if body
                else "pinned",
            }
            return httpx.Response(202, json=moved)
        if request.method == "GET":
            return httpx.Response(200, json={"volumes": [existing_ro]})
        if request.method == "DELETE":
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    volume = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
    with volume:
        assert volume.writable is False
        assert volume.attachment.id == READ_ID
        assert volume.attachment.update_policy == "watch"
        assert volume.fallback_reason is not None
        assert refusal.body["code"] in volume.fallback_reason

    assert not any(method == "DELETE" for method, _, _ in seen)
    assert all(
        not (method == "POST" and (body is None or body.get("mode") != "writable"))
        for method, _, body in seen
    )


def test_open_agent_predates_commit_guard_falls_back_without_retrying(
    clock: list[float],
) -> None:
    predates = Reply(
        409,
        {
            "code": "AGENT_PREDATES_COMMIT_GUARD",
            "message": "node agent predates commit guard",
            "retryable": True,
            "retry_after_sec": 5,
        },
    )
    fake = FakeTransport(
        [predates, Reply(200, {"volumes": []}), Reply(202, READ_ATTACHMENT)]
    )

    volume = SharedVolume.open(
        sync_client(fake, max_retries=2),
        SOURCE,
        target="kernels",
        tag="v1",
        timeout_sec=60.0,
    )

    assert volume is not None
    assert volume.writable is False
    assert volume.fallback_reason is not None
    assert "AGENT_PREDATES_COMMIT_GUARD" in volume.fallback_reason
    assert clock[0] == 0.0
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0].body["mode"] == "writable"
    assert "mode" not in fake.requests[2].body


def test_open_honours_cancel() -> None:
    cancel = threading.Event()
    cancel.set()
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])

    with pytest.raises(HotLoadTimeoutError, match="cancelled"):
        SharedVolume.open(
            sync_client(fake),
            SOURCE,
            target="kernels",
            tag="v1",
            cancel=cancel,
        )
    assert fake.requests == []

    # Cancel triggered on a retryable 503 aborts without sleeping or retrying.
    cancel2 = threading.Event()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        cancel2.set()
        return httpx.Response(
            503,
            json={
                "code": "UNAVAILABLE",
                "message": "restarting",
                "retryable": True,
                "retry_after_sec": 30,
            },
        )

    client2 = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=2,
    )
    start = time.monotonic()
    with pytest.raises(HotLoadTimeoutError, match="cancelled"):
        SharedVolume.open(
            client2,
            SOURCE,
            target="kernels",
            tag="v1",
            timeout_sec=60.0,
            cancel=cancel2,
        )
    assert calls == 1
    assert time.monotonic() - start < 0.5


def test_commit_cleanup_if_closed_honours_cancel() -> None:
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
            return httpx.Response(202, json=write_block("committing"))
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
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=True
    )
    assert volume is not None

    def run_commit() -> None:
        volume.commit(
            lambda _: True, timeout_sec=30.0, poll_interval_sec=0.05, cancel=cancel
        )

    t = threading.Thread(target=run_commit)
    t.start()
    assert in_commit.wait(timeout=2.0)

    volume.close(timeout_sec=0.05)

    cancel.set()
    t_cancel = time.monotonic()
    release_commit.set()
    t.join(timeout=5.0)
    elapsed = time.monotonic() - t_cancel

    assert elapsed < 0.5
    assert deletes == 0


def test_failed_attach_at_deadline_still_detaches_and_reports_cleanup_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    failed_att = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    deletes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            # Attach returns FAILED with only 0.1s left before the caller's deadline;
            # cleanup needs its own 2s budget to finish even past deadline.
            now[0] += 0.4
            return httpx.Response(202, json=failed_att)
        if request.method == "DELETE":
            deletes.append(request.url.path)
            if len(deletes) == 1:
                return httpx.Response(
                    409,
                    json={
                        "code": "DISCARD_INCOMPLETE",
                        "message": "discarding",
                        "retryable": True,
                        "retry_after_sec": 0.2,
                    },
                )
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=0,
    )
    with pytest.raises(HotLoadAttachError):
        SharedVolume.open(
            client, SOURCE, target="kernels", tag="v1", timeout_sec=0.5, fail_open=False
        )
    assert deletes == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{WRITABLE_ID}",
    ]

    # Cleanup failure on HotLoadAttachError surfaces to on_error.
    errors: list[HotLoadError] = []
    cleanup_failed = FakeTransport(
        [
            Reply(202, failed_att),
            Reply(
                500,
                {
                    "code": "INTERNAL",
                    "message": "detach failed",
                    "retryable": False,
                },
            ),
        ]
    )
    with pytest.raises(HotLoadAttachError):
        SharedVolume.open(
            sync_client(cleanup_failed, max_retries=0),
            SOURCE,
            target="kernels",
            tag="v1",
            fail_open=False,
            on_error=errors.append,
        )
    assert len(errors) == 1
    assert isinstance(errors[0], HotLoadAPIError)
    assert errors[0].code == "INTERNAL"


def test_ref_moved_cancel_during_reattach_detaches_late_writable_mount() -> None:
    cancel = threading.Event()
    mounted: dict[str, dict[str, Any]] = {}
    deletes: list[str] = []
    posts = 0

    class CancelMidStream(httpx.SyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __iter__(self) -> Iterator[bytes]:
            yield self._payload[:10]
            cancel.set()
            yield self._payload[10:]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        path = request.url.path
        if request.method == "POST" and path == "/v1/hotload/volumes":
            posts += 1
            if posts == 1:
                mounted["kernels"] = WRITABLE_ATTACHMENT
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            # Daemon creates the fresh writable mount before cancel aborts reading the reply.
            mounted["kernels"] = FRESH_WRITABLE_ATTACHMENT
            return httpx.Response(
                202,
                stream=CancelMidStream(json.dumps(FRESH_WRITABLE_ATTACHMENT).encode()),
            )
        if request.method == "POST" and path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if request.method == "GET" and path == "/v1/hotload/volumes":
            return httpx.Response(200, json={"volumes": list(mounted.values())})
        if request.method == "DELETE":
            deletes.append(path)
            att_id = path.rsplit("/", 1)[-1]
            if mounted.get("kernels", {}).get("id") == att_id:
                mounted.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {path}")

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=0,
        retry_interval_sec=0,
    )
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", fail_open=False
    )
    assert volume is not None

    with pytest.raises(HotLoadTimeoutError, match="cancelled"):
        volume.commit(lambda _: True, timeout_sec=10.0, cancel=cancel)

    assert "kernels" not in mounted
    assert deletes == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]


def test_deferred_close_preserves_timeout_poll_interval_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        if request.method == "DELETE":
            if now[0] < 4.0:
                return httpx.Response(
                    409,
                    json={
                        "code": "COMMIT_IN_FLIGHT",
                        "message": "commit in flight",
                        "retryable": False,
                    },
                )
            return httpx.Response(204)
        raise AssertionError(request)

    errors: list[HotLoadError] = []
    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0.1,
    )
    vol = SharedVolume.open(
        client,
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=errors.append,
    )
    assert vol is not None

    def apply(_: Path) -> bool:
        vol.close(timeout_sec=10.0, poll_interval_sec=0.5)
        return False

    vol.commit(apply, timeout_sec=30.0)
    assert errors == []
    assert now[0] == pytest.approx(4.0)
    assert sleeps == [pytest.approx(0.5)] * 8

    # Deferred close's own cancel stops cleanup even when commit had no cancel.
    now[0] = 0.0
    sleeps.clear()
    close_cancel = threading.Event()
    delete_calls = 0

    def cancel_handler(request: httpx.Request) -> httpx.Response:
        nonlocal delete_calls
        if request.method == "POST":
            return httpx.Response(202, json=WRITABLE_ATTACHMENT)
        delete_calls += 1
        close_cancel.set()
        return httpx.Response(
            409,
            json={
                "code": "COMMIT_IN_FLIGHT",
                "message": "commit in flight",
                "retryable": False,
            },
        )

    cancel_errors: list[HotLoadError] = []
    client2 = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(cancel_handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0.1,
    )
    vol2 = SharedVolume.open(
        client2,
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=cancel_errors.append,
    )
    assert vol2 is not None

    def apply_cancel(_: Path) -> bool:
        vol2.close(timeout_sec=10.0, poll_interval_sec=0.5, cancel=close_cancel)
        return False

    vol2.commit(apply_cancel, timeout_sec=30.0)
    assert delete_calls == 1
    assert sleeps == []
    assert len(cancel_errors) == 1
    assert isinstance(cancel_errors[0], HotLoadTimeoutError)


def test_close_retries_unavailable_within_deadline_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._shared.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", fake_sleep)

    unavailable = Reply(
        503,
        {
            "code": "UNAVAILABLE",
            "message": "Hot Load manager is restarting",
            "retryable": True,
            "retry_after_sec": 0.2,
        },
    )
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            unavailable,
            unavailable,
            unavailable,
            unavailable,
            Reply(204),
        ]
    )
    client = HotLoadClient(
        http_client_override=fake.sync_client(),
        max_retries=2,
        retry_interval_sec=0.1,
    )
    errors: list[HotLoadError] = []
    volume = SharedVolume.open(
        client, SOURCE, target="kernels", tag="v1", on_error=errors.append
    )
    volume.close(timeout_sec=5.0)

    assert errors == []
    assert sleeps == [pytest.approx(0.2)] * 4
    assert sum(1 for req in fake.requests if req.method == "DELETE") == 5


def test_open_source_unsupported_falls_back_to_read_only_without_retrying(
    clock: list[float],
) -> None:
    unsupported = Reply(
        501,
        {
            "code": "SOURCE_UNSUPPORTED",
            "message": "source volume format does not support writable mounts",
            "retryable": False,
        },
    )
    fake = FakeTransport(
        [unsupported, Reply(200, {"volumes": []}), Reply(202, READ_ATTACHMENT)]
    )

    volume = SharedVolume.open(
        sync_client(fake, max_retries=2),
        SOURCE,
        target="kernels",
        tag="v1",
        timeout_sec=60.0,
    )

    assert volume is not None
    assert volume.writable is False
    assert volume.fallback_reason is not None
    assert "SOURCE_UNSUPPORTED" in volume.fallback_reason
    assert clock[0] == 0.0
    assert [req.method for req in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0].body["mode"] == "writable"
    assert "mode" not in fake.requests[2].body


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_close_in_forked_child_does_not_detach_parents_mount(
    hotload_socket: Path,
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets and os.fork require POSIX")

    sock_path = hotload_socket
    detached: list[str] = []

    class ForkHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            raw = json.dumps(WRITABLE_ATTACHMENT).encode()
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_DELETE(self) -> None:
            detached.append(self.path)
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = _ThreadingUnixHTTPServer(str(sock_path), ForkHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with HotLoadClient(socket_path=sock_path, request_timeout_sec=5.0) as client:
            vol = SharedVolume.open(client, SOURCE, target="kernels", tag="v1")
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    vol.close()
                    code = 0
                finally:
                    os._exit(code)
            deadline = time.monotonic() + 5.0
            while True:
                waited, status = os.waitpid(pid, os.WNOHANG)
                if waited:
                    assert os.waitstatus_to_exitcode(status) == 0
                    break
                if time.monotonic() > deadline:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    pytest.fail("close() in forked child did not exit")
                time.sleep(0.01)
            assert detached == []
            vol.close()
            assert detached == [f"/v1/hotload/volumes/{WRITABLE_ID}"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_open_matches_digest_source_with_or_without_b3_prefix() -> None:
    bare_source = "bdn:cache/kernels@" + "1" * 64
    prefixed_att = {
        **READ_ATTACHMENT,
        "source": "bdn:Cache/Kernels@B3:" + "1" * 64,
    }
    fake = FakeTransport([TARGET_IN_USE, Reply(200, {"volumes": [prefixed_att]})])

    volume = SharedVolume.open(
        sync_client(fake),
        bare_source,
        target="kernels",
        writable=False,
        fail_open=False,
    )

    assert volume is not None
    assert volume.attachment.id == READ_ID
    assert [req.method for req in fake.requests] == ["POST", "GET"]


def test_open_target_in_use_does_not_detach_other_mode_or_filtered_failed_attachment() -> (
    None
):
    failed_writable = {**WRITABLE_ATTACHMENT, "state": "FAILED"}
    failed_read = {**READ_ATTACHMENT, "state": "FAILED"}
    failed_filtered_read = {**FILTERED_READ_ATTACHMENT, "state": "FAILED"}

    # Read-only open must never detach a FAILED writable attachment.
    ro_vs_rw = FakeTransport(
        [TARGET_IN_USE, Reply(200, {"volumes": [failed_writable]})]
    )
    with pytest.raises(HotLoadAPIError) as raised_ro:
        SharedVolume.open(
            sync_client(ro_vs_rw, max_retries=0),
            SOURCE,
            target="kernels",
            writable=False,
            fail_open=False,
        )
    assert raised_ro.value.code == "TARGET_IN_USE"
    assert [req.method for req in ro_vs_rw.requests] == ["POST", "GET"]

    # Writable open must never detach a FAILED read-only attachment.
    rw_vs_ro = FakeTransport([TARGET_IN_USE, Reply(200, {"volumes": [failed_read]})])
    with pytest.raises(HotLoadAPIError) as raised_rw:
        SharedVolume.open(
            sync_client(rw_vs_ro, max_retries=0),
            SOURCE,
            target="kernels",
            writable=True,
            fail_open=False,
        )
    assert raised_rw.value.code == "TARGET_IN_USE"
    assert [req.method for req in rw_vs_ro.requests] == ["POST", "GET"]

    # Read-only fallback after write refusal must never detach a FAILED writable attachment.
    fallback_vs_rw = FakeTransport(
        [FORBIDDEN, Reply(200, {"volumes": [failed_writable]})]
    )
    with pytest.raises(HotLoadAPIError) as raised_fb:
        SharedVolume.open(
            sync_client(fallback_vs_rw, max_retries=0),
            SOURCE,
            target="kernels",
            writable=True,
            fail_open=False,
        )
    assert raised_fb.value.code == "TARGET_IN_USE"
    assert isinstance(raised_fb.value.__cause__, HotLoadAPIError)
    assert raised_fb.value.__cause__.code == "PERMISSION_DENIED"
    assert [req.method for req in fallback_vs_rw.requests] == ["POST", "GET"]

    # Read-only open must never detach a filtered FAILED read attachment.
    ro_vs_filtered = FakeTransport(
        [TARGET_IN_USE, Reply(200, {"volumes": [failed_filtered_read]})]
    )
    with pytest.raises(HotLoadAPIError) as raised_flt:
        SharedVolume.open(
            sync_client(ro_vs_filtered, max_retries=0),
            SOURCE,
            target="kernels",
            writable=False,
            fail_open=False,
        )
    assert raised_flt.value.code == "TARGET_IN_USE"
    assert [req.method for req in ro_vs_filtered.requests] == ["POST", "GET"]

    # Same-mode unfiltered FAILED read attachment IS detached and retried.
    ro_vs_same = FakeTransport(
        [
            TARGET_IN_USE,
            Reply(200, {"volumes": [failed_read]}),
            Reply(204),
            Reply(202, READ_ATTACHMENT),
        ]
    )
    vol = SharedVolume.open(
        sync_client(ro_vs_same, max_retries=0),
        SOURCE,
        target="kernels",
        writable=False,
        fail_open=False,
    )
    assert vol is not None
    assert vol.attachment.id == READ_ID
    assert [req.method for req in ro_vs_same.requests] == [
        "POST",
        "GET",
        "DELETE",
        "POST",
    ]


def test_ref_moved_reattach_attach_error_and_connection_error_cleanup_and_track() -> (
    None
):
    # 1. HotLoadAttachError where cleanup detach fails: tracked so close() detaches it.
    failed_fresh = {**FRESH_WRITABLE_ATTACHMENT, "state": "FAILED"}
    deletes_a: list[str] = []
    posts_a = 0
    fresh_delete_attempts = 0
    errors_a: list[HotLoadError] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        nonlocal posts_a, fresh_delete_attempts
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            posts_a += 1
            return httpx.Response(
                202, json=WRITABLE_ATTACHMENT if posts_a == 1 else failed_fresh
            )
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if request.method == "DELETE":
            deletes_a.append(request.url.path)
            if request.url.path.endswith(WRITABLE_ID):
                return httpx.Response(204)
            fresh_delete_attempts += 1
            if fresh_delete_attempts == 1:
                return httpx.Response(
                    500,
                    json={"code": "INTERNAL", "message": "busy", "retryable": False},
                )
            return httpx.Response(204)
        raise AssertionError(request)

    c_a = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_a), base_url="http://bdn.local"
        ),
        max_retries=0,
    )
    vol_a = SharedVolume.open(
        c_a,
        SOURCE,
        target="kernels",
        tag="v1",
        fail_open=False,
        on_error=errors_a.append,
    )
    with pytest.raises(HotLoadAttachError):
        vol_a.commit(lambda _: True, timeout_sec=5.0)
    assert len(errors_a) == 1
    assert deletes_a == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]
    assert vol_a.attachment.id == FRESH_ID
    vol_a.close()
    vol_a.close()
    assert deletes_a == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]

    # 2. HotLoadConnectionError after daemon created mount: cleaned up immediately.
    mounted_b: dict[str, dict[str, Any]] = {}
    deletes_b: list[str] = []
    posts_b = 0

    def handler_b(request: httpx.Request) -> httpx.Response:
        nonlocal posts_b
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            posts_b += 1
            if posts_b == 1:
                mounted_b["kernels"] = WRITABLE_ATTACHMENT
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            mounted_b["kernels"] = FRESH_WRITABLE_ATTACHMENT
            raise httpx.RemoteProtocolError("daemon closed socket after creating mount")
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if request.method == "GET" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(200, json={"volumes": list(mounted_b.values())})
        if request.method == "DELETE":
            deletes_b.append(request.url.path)
            att_id = request.url.path.rsplit("/", 1)[-1]
            if mounted_b.get("kernels", {}).get("id") == att_id:
                mounted_b.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(request)

    c_b = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_b), base_url="http://bdn.local"
        ),
        max_retries=0,
    )
    vol_b = SharedVolume.open(c_b, SOURCE, target="kernels", tag="v1", fail_open=False)
    with pytest.raises(HotLoadConnectionError):
        vol_b.commit(lambda _: True, timeout_sec=5.0)
    assert "kernels" not in mounted_b
    assert deletes_b == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]
    vol_b.close()
    assert deletes_b == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]

    # 3. HotLoadConnectionError where cleanup detach fails: tracked so close() detaches it.
    mounted_c: dict[str, dict[str, Any]] = {}
    deletes_c: list[str] = []
    posts_c = 0
    fresh_del_c = 0

    def handler_c(request: httpx.Request) -> httpx.Response:
        nonlocal posts_c, fresh_del_c
        if request.method == "POST" and request.url.path == "/v1/hotload/volumes":
            posts_c += 1
            if posts_c == 1:
                mounted_c["kernels"] = WRITABLE_ATTACHMENT
                return httpx.Response(202, json=WRITABLE_ATTACHMENT)
            mounted_c["kernels"] = FRESH_WRITABLE_ATTACHMENT
            raise httpx.RemoteProtocolError("daemon closed socket after creating mount")
        if request.method == "POST" and request.url.path.endswith(":commit"):
            return httpx.Response(202, json=REF_MOVED_STRUCTURED)
        if request.method == "GET" and request.url.path == "/v1/hotload/volumes":
            return httpx.Response(200, json={"volumes": list(mounted_c.values())})
        if request.method == "DELETE":
            deletes_c.append(request.url.path)
            att_id = request.url.path.rsplit("/", 1)[-1]
            if att_id == FRESH_ID:
                fresh_del_c += 1
                if fresh_del_c == 1:
                    return httpx.Response(
                        500,
                        json={
                            "code": "INTERNAL",
                            "message": "busy",
                            "retryable": False,
                        },
                    )
            if mounted_c.get("kernels", {}).get("id") == att_id:
                mounted_c.pop("kernels", None)
            return httpx.Response(204)
        raise AssertionError(request)

    c_c = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler_c), base_url="http://bdn.local"
        ),
        max_retries=0,
    )
    vol_c = SharedVolume.open(c_c, SOURCE, target="kernels", tag="v1", fail_open=False)
    with pytest.raises(HotLoadConnectionError):
        vol_c.commit(lambda _: True, timeout_sec=5.0)
    assert "kernels" in mounted_c
    vol_c.close()
    assert "kernels" not in mounted_c
    assert deletes_c == [
        f"/v1/hotload/volumes/{WRITABLE_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
        f"/v1/hotload/volumes/{FRESH_ID}",
    ]
