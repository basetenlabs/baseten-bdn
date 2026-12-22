from __future__ import annotations

import asyncio
import gzip
import http.server
import json
import pickle
import socket
import socketserver
import sys
import threading
import time
import warnings
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest

from baseten.bdn.hotload import (
    AsyncHotLoadClient,
    AttachmentMode,
    AttachmentState,
    CommittedVersion,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadClient,
    HotLoadClientOptions,
    HotLoadCommitError,
    HotLoadCommitTimeoutError,
    HotLoadConnectionError,
    HotLoadError,
    HotLoadProtocolError,
    HotLoadTimeoutError,
    VolumeAttachment,
    WriteState,
)
from tests.conftest import FakeTransport, Reply

# Shapes follow hotloadd's `VolumeAttachment` serde output: `include` and
# `exclude` are omitted when empty, `state` is SCREAMING_SNAKE_CASE, and
# `pinned_source` always carries the full digest. Values are the staging smoke
# fixture volume.
SOURCE = "bdn:hotload-smoke/fixture"
PINNED = (
    "bdn:hotload-smoke/fixture@b3:"
    "2547205401ce7b172879a2c470f0f10e31248fe02ab250623a89faf66ed5722c"
)
ATTACHMENT_ID = "vol_01K4W8ZJ7P3Q9RXH2B6D5F8GTM"
READY_ATTACHMENT: dict[str, Any] = {
    "id": ATTACHMENT_ID,
    "revision": 2,
    "source": SOURCE,
    "target": "probe",
    "path": "/bdn/mounts/probe",
    "pinned_source": PINNED,
    "state": "READY",
}
FAILED_ATTACHMENT = {**READY_ATTACHMENT, "revision": 1, "state": "FAILED"}
FILTERED_ATTACHMENT = {
    **READY_ATTACHMENT,
    "include": ["*.json"],
    "exclude": ["config.json"],
}
UNAVAILABLE = Reply(
    503,
    {
        "code": "UNAVAILABLE",
        "message": "Hot Load manager is shutting down",
        "retryable": True,
    },
)
INVALID_SOURCE = Reply(
    400,
    {"code": "INVALID_SOURCE", "message": "expected a volume ref", "retryable": False},
)
NOT_FOUND = Reply(
    404,
    {
        "code": "NOT_FOUND",
        "message": 'Hot Load attachment "vol_missing" was not found',
        "retryable": False,
    },
)


def sync_client(fake: FakeTransport, **kwargs: Any) -> HotLoadClient:
    kwargs.setdefault("retry_interval_sec", 0)
    return HotLoadClient(http_client_override=fake.sync_client(), **kwargs)


def async_client(fake: FakeTransport, **kwargs: Any) -> AsyncHotLoadClient:
    kwargs.setdefault("retry_interval_sec", 0)
    return AsyncHotLoadClient(http_client_override=fake.async_client(), **kwargs)


def test_attach_posts_the_request_and_returns_the_ready_attachment() -> None:
    fake = FakeTransport([Reply(202, READY_ATTACHMENT)])

    attachment = sync_client(fake).attach(SOURCE, target="probe")

    assert attachment == VolumeAttachment.model_validate(READY_ATTACHMENT)
    assert attachment.state is AttachmentState.READY
    assert attachment.path == "/bdn/mounts/probe"
    assert attachment.include == ()
    (request,) = fake.requests
    assert request.method == "POST"
    assert request.path == "/v1/hotload/volumes"
    assert request.body == {"source": SOURCE, "target": "probe"}
    assert len(request.headers["idempotency-key"]) == 32


def test_attach_sends_filters() -> None:
    fake = FakeTransport([Reply(202, FILTERED_ATTACHMENT)])

    attachment = sync_client(fake).attach(
        SOURCE,
        target="probe",
        include=["*.json"],
        exclude=["config.json"],
    )

    assert attachment.include == ("*.json",)
    assert attachment.exclude == ("config.json",)
    (request,) = fake.requests
    assert request.body == {
        "source": SOURCE,
        "target": "probe",
        "include": ["*.json"],
        "exclude": ["config.json"],
    }
    assert len(request.headers["idempotency-key"]) == 32


def test_attach_raises_when_the_attachment_is_failed() -> None:
    fake = FakeTransport([Reply(202, FAILED_ATTACHMENT)])

    with pytest.raises(HotLoadAttachError, match="detach it before retrying") as raised:
        sync_client(fake).attach(SOURCE, target="probe")

    assert raised.value.attachment.state is AttachmentState.FAILED
    assert raised.value.attachment.id == ATTACHMENT_ID


@pytest.mark.parametrize("policy", [None, "watch"])
def test_attach_retries_retryable_errors_with_the_same_key(
    policy: Literal["watch"] | None,
) -> None:
    ready = {**READY_ATTACHMENT, **({"update_policy": policy} if policy else {})}
    fake = FakeTransport([UNAVAILABLE, Reply(202, ready)])

    sync_client(fake).attach(SOURCE, target="probe", update_policy=policy)

    first, second = fake.requests
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]
    assert first.body == second.body


def test_attach_gives_up_after_max_retries() -> None:
    fake = FakeTransport([UNAVAILABLE])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake, max_retries=2).attach(SOURCE, target="probe")

    assert raised.value.status_code == 503
    assert raised.value.code == "UNAVAILABLE"
    assert raised.value.retryable is True
    assert len(fake.requests) == 3


def test_attach_does_not_retry_a_rejected_request() -> None:
    fake = FakeTransport([INVALID_SOURCE])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake).attach("hf://models/weights", target="probe")

    assert raised.value.code == "INVALID_SOURCE"
    assert raised.value.retryable is False
    assert len(fake.requests) == 1


def test_attach_does_not_retry_after_a_read_timeout() -> None:
    fake = FakeTransport([Reply(error=httpx.ReadTimeout("slow bind"))])

    with pytest.raises(HotLoadTimeoutError, match="holds its target until detached"):
        sync_client(fake).attach(SOURCE, target="probe")

    assert len(fake.requests) == 1


def test_attach_does_not_retry_after_a_dropped_connection() -> None:
    fake = FakeTransport(
        [Reply(error=httpx.RemoteProtocolError("server disconnected"))]
    )

    with pytest.raises(
        HotLoadConnectionError, match="Inspect list_attachments"
    ) as raised:
        sync_client(fake).attach(SOURCE, target="probe")

    assert not isinstance(raised.value, HotLoadTimeoutError)
    assert len(fake.requests) == 1


def test_timeout_errors_are_not_connection_errors() -> None:
    # A caller falling back on "no socket, pod not opted in" must not swallow
    # a timed-out attach that may still hold its target.
    assert not issubclass(HotLoadTimeoutError, HotLoadConnectionError)
    assert issubclass(HotLoadTimeoutError, HotLoadError)


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("no such socket"), httpx.PoolTimeout("pool exhausted")],
    ids=["connect-error", "pool-timeout"],
)
def test_requests_the_daemon_never_saw_retry_for_every_method(
    error: httpx.HTTPError,
) -> None:
    fake = FakeTransport([Reply(error=error)])

    with pytest.raises(HotLoadConnectionError, match="could not connect") as raised:
        sync_client(fake, max_retries=1).detach(ATTACHMENT_ID)

    assert not isinstance(raised.value, HotLoadTimeoutError)
    assert len(fake.requests) == 2


def test_get_retries_after_a_dropped_response_but_delete_does_not() -> None:
    dropped = Reply(error=httpx.ReadError("connection reset"))

    listing = FakeTransport([dropped, Reply(200, {"volumes": []})])
    assert sync_client(listing).list_attachments() == []
    assert len(listing.requests) == 2

    deleting = FakeTransport([dropped])
    with pytest.raises(HotLoadConnectionError):
        sync_client(deleting).detach(ATTACHMENT_ID)
    assert len(deleting.requests) == 1


def test_non_transport_httpx_errors_are_protocol_errors() -> None:
    fake = FakeTransport([Reply(error=httpx.DecodingError("bad content-encoding"))])

    with pytest.raises(HotLoadProtocolError, match="unusable response"):
        sync_client(fake).list_attachments()
    assert len(fake.requests) == 1


def test_list_attachments_parses_the_volumes_array() -> None:
    fake = FakeTransport(
        [Reply(200, {"volumes": [READY_ATTACHMENT, FAILED_ATTACHMENT]})]
    )

    volumes = sync_client(fake).list_attachments()

    assert [volume.state for volume in volumes] == [
        AttachmentState.READY,
        AttachmentState.FAILED,
    ]
    assert fake.requests[0].method == "GET"
    assert fake.requests[0].path == "/v1/hotload/volumes"


def test_list_attachments_requires_the_volumes_key() -> None:
    fake = FakeTransport([Reply(200, {"mounts": [READY_ATTACHMENT]})])

    with pytest.raises(HotLoadProtocolError, match="volumes"):
        sync_client(fake).list_attachments()


def test_get_attachment_addresses_the_attachment_and_returns_failed_as_data() -> None:
    fake = FakeTransport([Reply(200, FAILED_ATTACHMENT)])

    attachment = sync_client(fake).get_attachment(ATTACHMENT_ID)

    assert attachment.state is AttachmentState.FAILED
    assert fake.requests[0].path == f"/v1/hotload/volumes/{ATTACHMENT_ID}"


def test_unknown_attachment_fields_are_ignored() -> None:
    # The daemon ships in the node image and this package in the model image,
    # so an additive daemon field must not break existing callers.
    fake = FakeTransport([Reply(200, {**READY_ATTACHMENT, "view_id": "abc"})])

    assert sync_client(fake).get_attachment(ATTACHMENT_ID).id == ATTACHMENT_ID


@pytest.mark.parametrize(
    "payload",
    [
        {**READY_ATTACHMENT, "state": "PREPARING"},
        {key: value for key, value in READY_ATTACHMENT.items() if key != "target"},
        {
            key: value
            for key, value in READY_ATTACHMENT.items()
            if key != "pinned_source"
        },
        {**READY_ATTACHMENT, "revision": -1},
        [READY_ATTACHMENT],
        None,
    ],
    ids=[
        "unknown-state",
        "missing-field",
        "read-without-pinned-source",
        "negative-revision",
        "not-an-object",
        "empty-body",
    ],
)
def test_attachments_off_contract_are_protocol_errors(payload: Any) -> None:
    fake = FakeTransport([Reply(200, payload)])

    with pytest.raises(HotLoadProtocolError, match="VolumeAttachment"):
        sync_client(fake).get_attachment(ATTACHMENT_ID)


def test_detach_returns_none_on_204() -> None:
    fake = FakeTransport([Reply(204)])

    assert sync_client(fake).detach(ATTACHMENT_ID) is None
    (request,) = fake.requests
    assert request.method == "DELETE"
    assert request.path == f"/v1/hotload/volumes/{ATTACHMENT_ID}"


def test_detach_surfaces_not_found() -> None:
    fake = FakeTransport([NOT_FOUND])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake).detach("vol_missing")

    assert raised.value.status_code == 404
    assert raised.value.code == "NOT_FOUND"


@pytest.mark.parametrize(
    "attachment_id",
    ["", "vol_a/../vol_b", "..", ".", "vol_abc?x=1", "vol_abc#f", "vol abc"],
)
def test_attachment_ids_must_be_one_plain_path_segment(attachment_id: str) -> None:
    fake = FakeTransport([Reply(204)])

    with pytest.raises(ValueError, match="attachment_id"):
        sync_client(fake).detach(attachment_id)
    assert fake.requests == []


def test_error_bodies_off_contract_are_protocol_errors() -> None:
    fake = FakeTransport([Reply(502, {"error": "bad gateway"})])

    with pytest.raises(HotLoadProtocolError, match="HTTP 502"):
        sync_client(fake).list_attachments()


def test_error_bodies_with_extra_fields_keep_their_retry_hint() -> None:
    fake = FakeTransport(
        [
            Reply(503, {**UNAVAILABLE.body, "request_id": "r1"}),
            Reply(200, {"volumes": []}),
        ]
    )

    assert sync_client(fake).list_attachments() == []
    assert len(fake.requests) == 2


def test_api_errors_survive_pickling() -> None:
    error = pickle.loads(
        pickle.dumps(HotLoadAPIError(503, "UNAVAILABLE", "draining", True))
    )
    assert (error.status_code, error.code, error.message, error.retryable) == (
        503,
        "UNAVAILABLE",
        "draining",
        True,
    )
    assert "HTTP 503 (UNAVAILABLE)" in str(error)

    attach_error = pickle.loads(
        pickle.dumps(
            HotLoadAttachError(VolumeAttachment.model_validate(FAILED_ATTACHMENT))
        )
    )
    assert attach_error.attachment.id == ATTACHMENT_ID


def test_healthy_reports_the_socket_state_with_one_short_probe() -> None:
    up = FakeTransport([Reply(204)])
    assert sync_client(up).healthy() is True
    assert up.requests[0].path == "/healthz"

    down = FakeTransport([Reply(error=httpx.ConnectError("refused"))])
    assert sync_client(down).healthy() is False
    assert len(down.requests) == 1

    draining = FakeTransport([UNAVAILABLE])
    assert sync_client(draining).healthy() is False
    assert len(draining.requests) == 1

    garbage = FakeTransport([Reply(502, {"error": "bad gateway"})])
    assert sync_client(garbage).healthy() is False


def test_reads_use_a_short_timeout_and_mutations_the_request_timeout() -> None:
    seen: list[httpx.Timeout] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(httpx.Timeout(**request.extensions["timeout"]))
        return httpx.Response(200, json={"volumes": []})

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=900)

    client.list_attachments()
    client.healthy()
    with pytest.raises(HotLoadProtocolError):
        client.attach(SOURCE, target="probe")

    listing, health, attach = seen
    assert listing.read == health.read == 10.0
    assert attach.read == pytest.approx(900.0)
    assert {timeout.connect for timeout in seen} == {5.0}


@pytest.mark.parametrize(
    "kwargs",
    [{"request_timeout_sec": 0}, {"max_retries": -1}, {"retry_interval_sec": -0.5}],
)
def test_options_reject_nonsense_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        HotLoadClientOptions(**kwargs)


def test_default_client_targets_the_pod_socket() -> None:
    client = HotLoadClient()
    try:
        assert client.options.socket_path.as_posix() == "/bdn/hotload.sock"
        assert client.options.request_timeout_sec == 600.0
        assert client.close_http_client_on_close is True
        assert client.http_client.headers["user-agent"].startswith("baseten-bdn/")
        assert client.http_client.timeout.connect == 5.0
    finally:
        client.close()


def test_override_client_is_left_open_by_default() -> None:
    fake = FakeTransport([Reply(204)])
    http_client = fake.sync_client()

    with HotLoadClient(http_client_override=http_client) as client:
        assert client.close_http_client_on_close is False
    assert not http_client.is_closed


async def test_async_attach_and_detach() -> None:
    fake = FakeTransport([Reply(202, READY_ATTACHMENT), Reply(204)])

    async with async_client(fake) as client:
        attachment = await client.attach(SOURCE, target="probe")
        await client.detach(attachment.id)

    assert attachment.pinned_source == PINNED
    assert [request.method for request in fake.requests] == ["POST", "DELETE"]
    assert len(fake.requests[0].headers["idempotency-key"]) == 32


@pytest.mark.parametrize("policy", [None, "watch"])
async def test_async_attach_retries_retryable_errors_with_the_same_key(
    policy: Literal["watch"] | None,
) -> None:
    ready = {**READY_ATTACHMENT, **({"update_policy": policy} if policy else {})}
    fake = FakeTransport([UNAVAILABLE, Reply(202, ready)])

    await async_client(fake).attach(SOURCE, target="probe", update_policy=policy)

    first, second = fake.requests
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]


async def test_async_attach_does_not_retry_after_a_read_timeout() -> None:
    fake = FakeTransport([Reply(error=httpx.ReadTimeout("slow bind"))])

    with pytest.raises(HotLoadTimeoutError):
        await async_client(fake).attach(SOURCE, target="probe")

    assert len(fake.requests) == 1


async def test_async_list_and_health() -> None:
    fake = FakeTransport([Reply(200, {"volumes": [READY_ATTACHMENT]}), UNAVAILABLE])
    client = async_client(fake)

    assert [volume.id for volume in await client.list_attachments()] == [ATTACHMENT_ID]
    assert await client.healthy() is False
    assert len(fake.requests) == 2
    await client.close()


SWAP_IN_FLIGHT = Reply(
    409,
    {
        "code": "SWAP_IN_FLIGHT",
        "message": f"Hot Load attachment {ATTACHMENT_ID} is still being moved to the version last asked for",
        "retryable": True,
    },
)
TARGET_IN_USE = Reply(
    409,
    {
        "code": "TARGET_IN_USE",
        "message": 'Hot Load target "probe" is already in use',
        "retryable": False,
    },
)
MOVED_PINNED = "bdn:hotload-smoke/fixture@b3:" + "f" * 64
MOVED_ATTACHMENT = {
    **READY_ATTACHMENT,
    "revision": 4,
    "source": f"{SOURCE}:v2",
    "pinned_source": MOVED_PINNED,
}


def test_attach_on_a_held_target_returns_the_moved_attachment() -> None:
    fake = FakeTransport([Reply(202, READY_ATTACHMENT), Reply(202, MOVED_ATTACHMENT)])
    client = sync_client(fake)

    first = client.attach(SOURCE, target="probe")
    moved = client.attach(f"{SOURCE}:v2", target="probe")

    assert (moved.id, moved.path) == (first.id, first.path)
    assert moved.pinned_source == MOVED_PINNED != first.pinned_source
    assert fake.requests[1].body == {"source": f"{SOURCE}:v2", "target": "probe"}


@pytest.fixture
def no_in_flight_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("baseten.bdn.hotload._client._IN_FLIGHT_POLL_INTERVAL_SEC", 0)


def test_attach_waits_out_a_move_in_flight_beyond_max_retries(
    no_in_flight_pause: None,
) -> None:
    fake = FakeTransport([SWAP_IN_FLIGHT] * 5 + [Reply(202, MOVED_ATTACHMENT)])

    moved = sync_client(fake, max_retries=0).attach(f"{SOURCE}:v2", target="probe")

    assert moved.pinned_source == MOVED_PINNED
    keys = {request.headers["idempotency-key"] for request in fake.requests}
    assert len(fake.requests) == 6 and len(keys) == 1


def test_attach_stops_waiting_for_a_move_at_the_request_timeout(
    clock: list[float],
) -> None:
    fake = FakeTransport([SWAP_IN_FLIGHT])
    client = sync_client(fake, request_timeout_sec=2.5)

    with pytest.raises(HotLoadAPIError) as raised:
        client.attach(SOURCE, target="probe")

    assert raised.value.code == "SWAP_IN_FLIGHT"
    assert len(fake.requests) == 3
    assert clock[0] == 2.0


def test_attach_cut_off_while_a_move_is_in_flight_reports_the_move(
    no_in_flight_pause: None,
) -> None:
    answers = iter([httpx.Response(409, json=SWAP_IN_FLIGHT.body)])

    def handler(request: httpx.Request) -> httpx.Response:
        for answer in answers:
            return answer
        raise httpx.ReadTimeout("the move outlasted the call")

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client)

    with pytest.raises(HotLoadAPIError) as raised:
        client.attach(SOURCE, target="probe")

    assert raised.value.code == "SWAP_IN_FLIGHT"
    assert isinstance(raised.value.__cause__, httpx.ReadTimeout)


def test_attach_bounds_the_whole_call_by_the_request_timeout(
    no_in_flight_pause: None, clock: list[float]
) -> None:
    read_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        read_timeouts.append(request.extensions["timeout"]["read"])
        clock[0] += 4
        return httpx.Response(409, json=SWAP_IN_FLIGHT.body)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(
        http_client_override=http_client, request_timeout_sec=10, retry_interval_sec=0
    )

    with pytest.raises(HotLoadAPIError):
        client.attach(SOURCE, target="probe")

    assert read_timeouts == [10.0, 6.0, 2.0]


def test_attach_does_not_retry_a_target_held_otherwise() -> None:
    fake = FakeTransport([TARGET_IN_USE])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake).attach("bdn:hotload-smoke/other", target="probe")

    assert raised.value.code == "TARGET_IN_USE"
    assert len(fake.requests) == 1


async def test_async_attach_waits_out_a_move_in_flight(
    no_in_flight_pause: None,
) -> None:
    fake = FakeTransport([SWAP_IN_FLIGHT] * 4 + [Reply(202, MOVED_ATTACHMENT)])

    moved = await async_client(fake, max_retries=0).attach(
        f"{SOURCE}:v2", target="probe"
    )

    assert moved.pinned_source == MOVED_PINNED
    assert len(fake.requests) == 5


# Writable shapes follow hotloadd's serde output: `mode` is present only when
# writable, `pinned_source` is absent for an empty seed, `write` appears only
# on the single-attachment GET, and 64-bit counts are decimal strings.
WRITABLE_SOURCE = "bdn:hotload-smoke/writable:epoch-5"
WRITABLE_ID = "vol_01K4WBCQ2M7N8P9R0S1T2V3W4X"
COMMITTED_DIGEST = "b3:" + "a" * 64
WRITABLE_ATTACHMENT: dict[str, Any] = {
    "id": WRITABLE_ID,
    "revision": 3,
    "source": WRITABLE_SOURCE,
    "target": "ckpt",
    "path": "/bdn/mounts/ckpt",
    "state": "READY",
    "mode": "writable",
}


def write_block(state: str, **fields: Any) -> dict[str, Any]:
    return {
        "state": state,
        "files_open_for_write": 0,
        "bytes_written": "20971520",
        "bytes_dirty": "0",
        "bytes_staged": "0",
        "bytes_uploaded": "20971520",
        "upload_rate_bytes_per_sec": "0",
        **fields,
    }


COMMITTING = write_block("committing")
COMMITTED = write_block(
    "committed",
    committed={"digest": COMMITTED_DIGEST, "sequence": "7", "tags": ["epoch-5"]},
)
VERSION = CommittedVersion(digest=COMMITTED_DIGEST, sequence=7, tags=("epoch-5",))


def with_write(write: dict[str, Any] | None) -> Reply:
    if write is None:
        return Reply(200, WRITABLE_ATTACHMENT)
    return Reply(200, {**WRITABLE_ATTACHMENT, "write": write})


@pytest.fixture
def no_commit_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("baseten.bdn.hotload._client._COMMIT_POLL_INTERVAL_SEC", 0)


def test_writable_attach_sends_the_write_fields_and_parses_an_empty_seed() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])

    attachment = sync_client(fake).attach(
        WRITABLE_SOURCE,
        target="ckpt",
        mode="writable",
        tag="epoch-5",
        if_missing="empty",
        on_abort="discard",
        recovery_ttl_sec=3600,
        durability="commit",
        write_buffer_bytes=64 * 1024 * 1024,
    )

    assert attachment.mode is AttachmentMode.WRITABLE
    assert attachment.pinned_source is None
    assert attachment.write is None
    (request,) = fake.requests
    assert request.path == "/v1/hotload/volumes"
    assert request.body == {
        "mode": "writable",
        "source": WRITABLE_SOURCE,
        "target": "ckpt",
        "tag": "epoch-5",
        "if_missing": "empty",
        "on_abort": "discard",
        "recovery_ttl_sec": "3600",
        "durability": "commit",
        "write_buffer_bytes": "67108864",
    }
    assert len(request.headers["idempotency-key"]) == 32


def test_writable_attach_leaves_unset_fields_to_the_daemon() -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])

    sync_client(fake).attach(WRITABLE_SOURCE, target="ckpt", mode="writable")

    assert fake.requests[0].body == {
        "mode": "writable",
        "source": WRITABLE_SOURCE,
        "target": "ckpt",
    }


def test_read_attachments_report_read_mode() -> None:
    attachment = VolumeAttachment.model_validate(READY_ATTACHMENT)

    assert attachment.mode is AttachmentMode.READ
    assert attachment.write is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tag": "epoch-5"}, "tag apply only to mode='writable'"),
        ({"recovery_ttl_sec": 0}, "recovery_ttl_sec apply only"),
        ({"privileged_xattrs": True}, "privileged_xattrs apply only"),
        ({"mode": "writable", "include": ["*.json"]}, "no include or exclude"),
        ({"mode": "writable", "exclude": ["*.md"]}, "no include or exclude"),
        ({"mode": "rw"}, "mode must be"),
    ],
    ids=[
        "tag-on-read",
        "zero-ttl-on-read",
        "xattrs-on-read",
        "include-on-writable",
        "exclude-on-writable",
        "unknown-mode",
    ],
)
def test_attach_refuses_arguments_its_mode_does_not_take(
    kwargs: dict[str, Any], match: str
) -> None:
    fake = FakeTransport([Reply(202, READY_ATTACHMENT)])

    with pytest.raises(ValueError, match=match):
        sync_client(fake).attach(SOURCE, target="probe", **kwargs)
    assert fake.requests == []


def test_get_attachment_parses_the_write_block() -> None:
    fake = FakeTransport(
        [with_write(write_block("open", files_closing=1, write_buffer_bytes="16"))]
    )

    write = sync_client(fake).get_attachment(WRITABLE_ID).write

    assert write is not None
    assert write.state is WriteState.OPEN
    assert write.bytes_written == 20971520
    assert write.files_closing == 1
    assert write.write_buffer_bytes == 16
    assert write.committed is None


def test_commit_posts_the_request_and_waits_for_the_version(
    no_commit_pause: None,
) -> None:
    fake = FakeTransport(
        [
            Reply(202, COMMITTING),
            with_write(COMMITTING),
            with_write(None),  # the mount did not answer this read
            with_write(COMMITTED),
        ]
    )

    version = sync_client(fake).commit(
        WRITABLE_ID,
        tags=["epoch-5"],
        update_head=True,
        expect={"head": COMMITTED_DIGEST, "epoch-5": None},
    )

    assert version == VERSION
    post, *polls = fake.requests
    assert post.method == "POST"
    assert post.path == f"/v1/hotload/volumes/{WRITABLE_ID}:commit"
    assert post.body == {
        "tags": ["epoch-5"],
        "update_head": True,
        "expect": {"head": COMMITTED_DIGEST, "epoch-5": None},
    }
    assert len(post.headers["idempotency-key"]) == 32
    assert [(poll.method, poll.path) for poll in polls] == [
        ("GET", f"/v1/hotload/volumes/{WRITABLE_ID}")
    ] * 3


def test_commit_answered_committed_returns_without_polling() -> None:
    fake = FakeTransport([Reply(202, COMMITTED)])

    assert sync_client(fake).commit(WRITABLE_ID) == VERSION
    (request,) = fake.requests
    assert request.body == {"tags": [], "update_head": False}


def test_commit_raises_when_the_mount_reports_it_failed(
    no_commit_pause: None,
) -> None:
    failed = write_block(
        "failed", error='REF_MOVED: tag "epoch-5" moved since the mount seeded'
    )
    fake = FakeTransport([Reply(202, COMMITTING), with_write(failed)])

    with pytest.raises(HotLoadCommitError, match="REF_MOVED") as raised:
        sync_client(fake).commit(WRITABLE_ID, tags=["epoch-5"])

    assert raised.value.attachment_id == WRITABLE_ID
    assert raised.value.write is not None
    assert raised.value.write.state is WriteState.FAILED
    assert (raised.value.code, raised.value.retryable) == (None, None)


def test_commit_error_carries_the_code_a_newer_daemon_reports(
    no_commit_pause: None,
) -> None:
    failed = write_block(
        "failed",
        error={
            "code": "REF_MOVED",
            "message": 'tag "epoch-5" moved since the mount seeded',
            "retryable": False,
        },
    )
    fake = FakeTransport([Reply(202, COMMITTING), with_write(failed)])

    with pytest.raises(HotLoadCommitError, match="REF_MOVED: tag") as raised:
        sync_client(fake).commit(WRITABLE_ID, tags=["epoch-5"])

    assert (raised.value.code, raised.value.retryable) == ("REF_MOVED", False)
    assert pickle.loads(pickle.dumps(raised.value)).code == "REF_MOVED"


def test_write_error_keeps_a_code_this_client_does_not_know() -> None:
    failed = write_block(
        "failed",
        error={"code": "SOMETHING_NEW", "message": "new", "retryable": True, "x": 1},
    )
    fake = FakeTransport([with_write(failed)])

    write = sync_client(fake).get_attachment(WRITABLE_ID).write

    assert write is not None and write.error is not None
    assert (write.error.code, write.error.retryable) == ("SOMETHING_NEW", True)


def test_commit_stops_waiting_when_the_attachment_fails(no_commit_pause: None) -> None:
    mount_gone = Reply(200, {**WRITABLE_ATTACHMENT, "state": "FAILED"})
    fake = FakeTransport([Reply(202, COMMITTING), with_write(None), mount_gone])

    with pytest.raises(HotLoadCommitError, match="FAILED") as raised:
        sync_client(fake).commit(WRITABLE_ID, tags=["epoch-5"])

    assert raised.value.write is None
    assert raised.value.idempotency_key == fake.requests[0].headers["idempotency-key"]
    assert len(fake.requests) == 3
    assert pickle.loads(pickle.dumps(raised.value)).idempotency_key is not None


def test_commit_refuses_a_version_that_lacks_its_tags() -> None:
    later = write_block(
        "committed",
        committed={"digest": COMMITTED_DIGEST, "sequence": "8", "tags": ["epoch-6"]},
    )
    fake = FakeTransport([Reply(202, later)])

    with pytest.raises(HotLoadCommitError, match="later commit") as raised:
        sync_client(fake).commit(
            WRITABLE_ID, tags=["epoch-5"], idempotency_key="epoch-5-commit"
        )

    assert raised.value.write is not None
    assert raised.value.write.committed is not None
    assert raised.value.write.committed.tags == ("epoch-6",)


def test_commit_raises_when_the_mount_holds_no_commit(no_commit_pause: None) -> None:
    fake = FakeTransport([Reply(202, COMMITTING), with_write(write_block("open"))])

    with pytest.raises(HotLoadCommitError, match="holds no commit"):
        sync_client(fake).commit(WRITABLE_ID)
    assert len(fake.requests) == 2


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A monotonic clock that only the client's sleeps move forward."""
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    async def async_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sleep)
    monkeypatch.setattr("baseten.bdn.hotload._client.asyncio.sleep", async_sleep)
    return now


def test_commit_stops_waiting_at_its_timeout_and_resumes_under_its_key(
    clock: list[float],
) -> None:
    fake = FakeTransport([Reply(202, COMMITTING), with_write(COMMITTING)])

    with pytest.raises(HotLoadCommitTimeoutError, match="idempotency_key") as raised:
        sync_client(fake).commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=1.5)
    # Polls at 0 s, 1 s and 2 s, then gives up past 1.5 s.
    assert [request.method for request in fake.requests] == ["POST"] + ["GET"] * 3
    key = fake.requests[0].headers["idempotency-key"]
    assert raised.value.idempotency_key == key
    assert raised.value.attachment_id == WRITABLE_ID
    assert isinstance(raised.value, HotLoadTimeoutError)

    # The daemon answers a repeated key with the commit that ran.
    resumed = FakeTransport([Reply(202, COMMITTED)])
    version = sync_client(resumed).commit(
        WRITABLE_ID, tags=["epoch-5"], idempotency_key=raised.value.idempotency_key
    )
    assert version == VERSION
    (replay,) = resumed.requests
    assert replay.headers["idempotency-key"] == key
    assert replay.body == fake.requests[0].body


def test_commit_timeout_bounds_the_commit_request_and_its_retries(
    clock: list[float],
) -> None:
    read_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        read_timeout = request.extensions["timeout"]["read"]
        read_timeouts.append(read_timeout)
        clock[0] += read_timeout
        raise httpx.ReadTimeout("slow fence")

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=600)

    with pytest.raises(HotLoadTimeoutError):
        client.commit(WRITABLE_ID, timeout_sec=30)

    assert read_timeouts == [30.0]


def test_commit_wait_polls_through_reads_that_fail_for_a_while(
    no_commit_pause: None,
) -> None:
    mount_unreachable = Reply(
        503,
        {
            "code": "MOUNT_UNREACHABLE",
            "message": "the mount is restarting",
            "retryable": True,
        },
    )
    fake = FakeTransport(
        [
            Reply(202, COMMITTING),
            mount_unreachable,
            Reply(error=httpx.ReadError("connection reset")),
            with_write(COMMITTED),
        ]
    )

    assert sync_client(fake, max_retries=0).commit(WRITABLE_ID) == VERSION
    assert len(fake.requests) == 4


def test_commit_wait_stops_on_a_read_refused_for_good(no_commit_pause: None) -> None:
    fake = FakeTransport([Reply(202, COMMITTING), NOT_FOUND])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake).commit(WRITABLE_ID)

    assert raised.value.code == "NOT_FOUND"
    assert len(fake.requests) == 2


def test_commit_is_retried_under_its_key_after_a_dropped_connection() -> None:
    fake = FakeTransport(
        [
            Reply(error=httpx.RemoteProtocolError("server disconnected")),
            Reply(202, COMMITTED),
        ]
    )

    assert sync_client(fake).commit(WRITABLE_ID, tags=["epoch-5"]) == VERSION

    first, second = fake.requests
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]
    assert first.body == second.body


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("slow fence"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.ConnectError("refused"),
    ],
    ids=["read-timeout", "dropped", "never-sent"],
)
def test_a_cut_off_commit_reports_its_key(error: httpx.HTTPError) -> None:
    fake = FakeTransport([Reply(error=error)])

    with pytest.raises(HotLoadCommitTimeoutError, match="was cut off") as raised:
        sync_client(fake, max_retries=0).commit(WRITABLE_ID, idempotency_key="k-1")

    assert raised.value.idempotency_key == "k-1"
    restored = pickle.loads(pickle.dumps(raised.value))
    assert (restored.attachment_id, restored.idempotency_key) == (WRITABLE_ID, "k-1")
    assert str(restored) == str(raised.value)


@pytest.mark.parametrize("key", ["", " k", "k ", "k\n", "ключ", "k" * 257])
def test_commit_keys_must_be_a_header_safe_ascii_string(key: str) -> None:
    fake = FakeTransport([Reply(202, COMMITTED)])

    with pytest.raises(ValueError, match="idempotency_key"):
        sync_client(fake).commit(WRITABLE_ID, idempotency_key=key)
    assert fake.requests == []


def test_a_caller_key_is_sent_as_given() -> None:
    fake = FakeTransport([Reply(202, COMMITTED)])

    sync_client(fake).commit(WRITABLE_ID, idempotency_key="epoch-5 run 42")

    assert fake.requests[0].headers["idempotency-key"] == "epoch-5 run 42"


def test_commit_tags_must_be_a_sequence_of_names() -> None:
    fake = FakeTransport([Reply(202, COMMITTED)])

    with pytest.raises(TypeError, match="tags"):
        sync_client(fake).commit(WRITABLE_ID, tags="epoch-5")
    assert fake.requests == []


CLAIM_HELD = Reply(
    409,
    {
        "code": "CLAIM_HELD",
        "message": 'upload claim "epoch-5" is held by another writer',
        "retryable": True,
        "retry_after_sec": 30,
    },
)


def test_retries_pause_for_the_wait_the_daemon_asks_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", pauses.append)
    fake = FakeTransport([CLAIM_HELD, Reply(202, WRITABLE_ATTACHMENT)])

    sync_client(fake, retry_interval_sec=0.1).attach(
        WRITABLE_SOURCE, target="ckpt", mode="writable", if_missing="empty"
    )

    assert pauses == [30.0]
    first, second = fake.requests
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]


def test_retry_after_comes_from_the_header_when_the_body_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", pauses.append)

    def handler(request: httpx.Request) -> httpx.Response:
        if not pauses:
            return httpx.Response(
                503,
                headers={"Retry-After": "5"},
                json={
                    "code": "MOUNT_UNREACHABLE",
                    "message": "the mount is restarting",
                    "retryable": True,
                },
            )
        return httpx.Response(202, json=COMMITTED)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, retry_interval_sec=0.1)

    assert client.commit(WRITABLE_ID) == VERSION
    assert pauses == [5.0]


def test_the_daemons_wait_is_on_the_raised_error() -> None:
    fake = FakeTransport([CLAIM_HELD])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake, max_retries=0).attach(
            WRITABLE_SOURCE, target="ckpt", mode="writable", if_missing="empty"
        )

    assert raised.value.code == "CLAIM_HELD"
    assert raised.value.retry_after_sec == 30.0

    error = pickle.loads(pickle.dumps(raised.value))
    assert error.retry_after_sec == 30.0


@pytest.mark.parametrize("wait", [-1, "soon", True, [30]])
def test_an_unusable_wait_in_the_body_keeps_the_error(wait: Any) -> None:
    fake = FakeTransport([Reply(409, {**CLAIM_HELD.body, "retry_after_sec": wait})])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake, max_retries=0).attach(
            WRITABLE_SOURCE, target="ckpt", mode="writable", if_missing="empty"
        )

    assert raised.value.code == "CLAIM_HELD"
    assert raised.value.retry_after_sec is None


@pytest.mark.parametrize("header", ["²", "-5", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_an_unusable_retry_after_header_is_ignored(header: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            headers=[(b"Retry-After", header.encode("utf-8"))],
            json=UNAVAILABLE.body,
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, max_retries=0)

    with pytest.raises(HotLoadAPIError) as raised:
        client.list_attachments()

    assert raised.value.retry_after_sec is None


async def test_async_writable_attach_commit_and_detach(
    no_commit_pause: None,
) -> None:
    fake = FakeTransport(
        [
            Reply(202, WRITABLE_ATTACHMENT),
            Reply(202, COMMITTING),
            with_write(COMMITTED),
            Reply(204),
        ]
    )

    async with async_client(fake) as client:
        attachment = await client.attach(
            WRITABLE_SOURCE, target="ckpt", mode="writable", tag="epoch-5"
        )
        version = await client.commit(attachment.id, tags=["epoch-5"])
        await client.detach(attachment.id)

    assert version == VERSION
    assert [request.method for request in fake.requests] == [
        "POST",
        "POST",
        "GET",
        "DELETE",
    ]


async def test_async_commit_raises_a_failed_commit(no_commit_pause: None) -> None:
    fake = FakeTransport(
        [Reply(202, COMMITTING), with_write(write_block("failed", error="discarded"))]
    )

    with pytest.raises(HotLoadCommitError, match="discarded"):
        await async_client(fake).commit(WRITABLE_ID)


async def test_async_cut_off_commit_reports_its_key() -> None:
    fake = FakeTransport([Reply(error=httpx.ReadTimeout("slow fence"))])

    with pytest.raises(HotLoadCommitTimeoutError) as raised:
        await async_client(fake, max_retries=0).commit(WRITABLE_ID)

    assert raised.value.idempotency_key == fake.requests[0].headers["idempotency-key"]


def test_the_daemons_wait_is_capped_at_the_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", pauses.append)
    busy_for_a_day = Reply(503, {**UNAVAILABLE.body, "retry_after_sec": 86400})
    fake = FakeTransport([busy_for_a_day, Reply(204)])

    sync_client(fake, request_timeout_sec=45).detach(ATTACHMENT_ID)

    assert pauses == [45.0]


def test_a_read_waits_no_longer_than_its_own_short_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", pauses.append)
    busy_for_a_day = Reply(503, {**UNAVAILABLE.body, "retry_after_sec": 86400})
    fake = FakeTransport([busy_for_a_day, Reply(200, {"volumes": []})])

    assert sync_client(fake).list_attachments() == []

    assert pauses == [10.0]


def test_attach_does_not_wait_past_its_request_timeout(clock: list[float]) -> None:
    held_for_a_day = Reply(409, {**CLAIM_HELD.body, "retry_after_sec": 86400})
    fake = FakeTransport([held_for_a_day])

    with pytest.raises(HotLoadAPIError) as raised:
        sync_client(fake, request_timeout_sec=45).attach(
            WRITABLE_SOURCE, target="ckpt", mode="writable", if_missing="empty"
        )

    assert raised.value.code == "CLAIM_HELD"
    assert raised.value.retry_after_sec == 86400
    assert len(fake.requests) == 1 and clock[0] == 0.0


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("source", [SOURCE, SOURCE + ":live"])
@pytest.mark.parametrize("policy", [None, "pinned", "watch"])
async def test_attach_update_policy_wire_contract(
    asynchronous: bool,
    source: str,
    policy: Literal["pinned", "watch"] | None,
) -> None:
    ready = {**READY_ATTACHMENT, "source": source}
    if policy is not None:
        ready["update_policy"] = policy
    fake = FakeTransport([Reply(202, ready)])
    if asynchronous:
        attachment = await async_client(fake).attach(
            source, target="probe", update_policy=policy
        )
    else:
        attachment = sync_client(fake).attach(
            source, target="probe", update_policy=policy
        )
    assert attachment == VolumeAttachment.model_validate(ready)
    (request,) = fake.requests
    expected = {"source": source, "target": "probe"}
    if policy is not None:
        expected["update_policy"] = policy
    assert request.body == expected
    assert request.method == "POST"
    assert request.path == "/v1/hotload/volumes"
    assert len(request.headers["idempotency-key"]) == 32


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"update_policy": "latest"}, "update_policy must be"),
        ({"update_policy": ""}, "update_policy must be"),
        ({"update_policy": False}, "update_policy must be"),
        ({"update_policy": "watch", "mode": "writable"}, "requires mode='read'"),
    ],
)
async def test_attach_rejects_invalid_update_policy_before_sending(
    asynchronous: bool, kwargs: dict[str, Any], match: str
) -> None:
    fake = FakeTransport([Reply(202, READY_ATTACHMENT)])
    with pytest.raises(ValueError, match=match):
        if asynchronous:
            await async_client(fake).attach(SOURCE, target="probe", **kwargs)
        else:
            sync_client(fake).attach(SOURCE, target="probe", **kwargs)
    assert fake.requests == []


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_writable_attach_accepts_explicit_pinned_policy(
    asynchronous: bool,
) -> None:
    fake = FakeTransport([Reply(202, WRITABLE_ATTACHMENT)])
    kwargs: dict[str, Any] = {
        "target": "ckpt",
        "mode": "writable",
        "update_policy": "pinned",
    }
    if asynchronous:
        await async_client(fake).attach(WRITABLE_SOURCE, **kwargs)
    else:
        sync_client(fake).attach(WRITABLE_SOURCE, **kwargs)
    assert fake.requests[0].body == {
        "source": WRITABLE_SOURCE,
        "target": "ckpt",
        "mode": "writable",
        "update_policy": "pinned",
    }


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_disable_watch_preserves_attachment_and_returns_final_pin(
    asynchronous: bool,
) -> None:
    source = SOURCE + ":live"
    moved = PINNED.rsplit("@", 1)[0] + "@b3:" + "b" * 64
    fake = FakeTransport(
        [
            Reply(
                202, {**READY_ATTACHMENT, "source": source, "update_policy": "watch"}
            ),
            Reply(
                202,
                {
                    **READY_ATTACHMENT,
                    "source": source,
                    "pinned_source": moved,
                    "update_policy": "pinned",
                },
            ),
        ]
    )
    if asynchronous:
        client = async_client(fake)
        watched = await client.attach(source, target="probe", update_policy="watch")
        pinned = await client.attach(source, target="probe", update_policy="pinned")
    else:
        sync = sync_client(fake)
        watched = sync.attach(source, target="probe", update_policy="watch")
        pinned = sync.attach(source, target="probe", update_policy="pinned")
    assert watched.update_policy == "watch"
    assert pinned.update_policy == "pinned"
    assert watched.id == pinned.id == ATTACHMENT_ID
    assert watched.path == pinned.path
    assert watched.pinned_source == PINNED
    assert pinned.pinned_source == moved
    assert [r.body["update_policy"] for r in fake.requests] == ["watch", "pinned"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_watch_digest_source_returns_daemon_validation_error(
    asynchronous: bool,
) -> None:
    fake = FakeTransport(
        [
            Reply(
                400,
                {
                    "code": "INVALID_UPDATE_POLICY",
                    "message": 'update_policy "watch" requires a read attachment with a tag or head source',
                    "retryable": False,
                },
            )
        ]
    )
    with pytest.raises(HotLoadAPIError) as raised:
        if asynchronous:
            await async_client(fake).attach(
                PINNED, target="probe", update_policy="watch"
            )
        else:
            sync_client(fake).attach(PINNED, target="probe", update_policy="watch")
    assert raised.value.code == "INVALID_UPDATE_POLICY"
    assert not raised.value.retryable
    assert len(fake.requests) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("requested", [None, "pinned", "watch"])
@pytest.mark.parametrize("reported", [None, "pinned", "watch"])
async def test_attach_checks_watch_confirmation_without_retrying_or_detaching(
    asynchronous: bool,
    requested: Literal["pinned", "watch"] | None,
    reported: Literal["pinned", "watch"] | None,
) -> None:
    ready = {**READY_ATTACHMENT, **({"update_policy": reported} if reported else {})}
    fake = FakeTransport([Reply(202, ready)])

    async def attach() -> VolumeAttachment:
        if asynchronous:
            return await async_client(fake).attach(
                SOURCE, target="probe", update_policy=requested
            )
        return sync_client(fake).attach(SOURCE, target="probe", update_policy=requested)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        attachment = await attach()
    if requested == "watch" and reported != "watch":
        assert len(caught) == 1
        assert caught[0].category is UserWarning
        message = str(caught[0].message)
        assert "watching was not confirmed" in message
        assert attachment.id in message
        assert attachment.path in message
        assert caught[0].filename == __file__
        if reported is None:
            assert "did not report its update policy" in message
        else:
            assert "reported update_policy='pinned'" in message
    else:
        assert caught == []
    assert attachment == VolumeAttachment.model_validate(ready)
    assert attachment.update_policy == reported
    assert attachment.id == ATTACHMENT_ID
    assert attachment.path == READY_ATTACHMENT["path"]
    assert [(r.method, r.path) for r in fake.requests] == [
        ("POST", "/v1/hotload/volumes")
    ]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("reported", [None, "pinned", "watch"])
async def test_get_and_list_expose_effective_policy_without_enforcing_watch(
    asynchronous: bool,
    reported: Literal["pinned", "watch"] | None,
) -> None:
    ready = {**READY_ATTACHMENT, **({"update_policy": reported} if reported else {})}
    fake = FakeTransport([Reply(200, ready), Reply(200, {"volumes": [ready]})])
    if asynchronous:
        client = async_client(fake)
        attachment = await client.get_attachment(ATTACHMENT_ID)
        listing = await client.list_attachments()
    else:
        sync = sync_client(fake)
        attachment = sync.get_attachment(ATTACHMENT_ID)
        listing = sync.list_attachments()
    assert attachment.update_policy == reported
    assert listing == [attachment]
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_failed_attach_takes_precedence_over_unconfirmed_watch(
    asynchronous: bool,
) -> None:
    fake = FakeTransport([Reply(202, FAILED_ATTACHMENT)])
    with pytest.raises(HotLoadAttachError) as raised:
        if asynchronous:
            await async_client(fake).attach(
                SOURCE, target="probe", update_policy="watch"
            )
        else:
            sync_client(fake).attach(SOURCE, target="probe", update_policy="watch")
    assert raised.value.attachment.state is AttachmentState.FAILED
    assert len(fake.requests) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_unknown_effective_policy_is_a_protocol_error(asynchronous: bool) -> None:
    fake = FakeTransport([Reply(202, {**READY_ATTACHMENT, "update_policy": "invalid"})])
    with pytest.raises(HotLoadProtocolError):
        if asynchronous:
            await async_client(fake).attach(
                SOURCE, target="probe", update_policy="watch"
            )
        else:
            sync_client(fake).attach(SOURCE, target="probe", update_policy="watch")
    assert len(fake.requests) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_commit_clamps_poll_sleep_to_deadline_and_respects_poll_interval(
    asynchronous: bool,
    clock: list[float],
) -> None:
    fake = FakeTransport([Reply(202, COMMITTING), with_write(COMMITTING)])

    with pytest.raises(HotLoadCommitTimeoutError):
        if asynchronous:
            await async_client(fake).commit(WRITABLE_ID, timeout_sec=0.25)
        else:
            sync_client(fake).commit(WRITABLE_ID, timeout_sec=0.25)

    assert clock[0] == pytest.approx(0.25)
    assert [r.method for r in fake.requests] == ["POST", "GET", "GET"]

    fast = FakeTransport([Reply(202, COMMITTING), with_write(COMMITTING)])
    clock[0] = 0.0
    with pytest.raises(HotLoadCommitTimeoutError):
        if asynchronous:
            await async_client(fast).commit(
                WRITABLE_ID, timeout_sec=0.25, poll_interval_sec=0.1
            )
        else:
            sync_client(fast).commit(
                WRITABLE_ID, timeout_sec=0.25, poll_interval_sec=0.1
            )

    assert clock[0] == pytest.approx(0.25)
    assert [r.method for r in fast.requests] == ["POST", "GET", "GET", "GET", "GET"]


def test_commit_aborts_immediately_when_cancelled(clock: list[float]) -> None:
    cancel = threading.Event()
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "POST":
            return httpx.Response(202, json=COMMITTING)
        polls += 1
        if polls == 2:
            cancel.set()
        return httpx.Response(200, json={**WRITABLE_ATTACHMENT, "write": COMMITTING})

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client)

    with pytest.raises(HotLoadCommitTimeoutError, match="cancelled") as raised:
        client.commit(
            WRITABLE_ID, timeout_sec=30.0, poll_interval_sec=0.01, cancel=cancel
        )

    assert polls == 2
    assert raised.value.idempotency_key


def test_slow_drip_response_stream_aborts_at_deadline(clock: list[float]) -> None:
    class SlowDrip(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b'{"id":'
            clock[0] += 11.0
            yield b'"too-late"}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, stream=SlowDrip())

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://bdn.local"
    )
    client = HotLoadClient(http_client_override=http_client, request_timeout_sec=10.0)

    with pytest.raises(HotLoadTimeoutError):
        client.attach(SOURCE, target="probe")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_slow_single_chunk_response_aborts_past_deadline(
    asynchronous: bool, clock: list[float]
) -> None:
    payload = json.dumps(READY_ATTACHMENT).encode()

    class SlowSyncBody(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            clock[0] += 11.0
            yield payload

    class SlowAsyncBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            clock[0] += 11.0
            yield payload

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(202, stream=SlowAsyncBody())

        async_http = httpx.AsyncClient(
            transport=httpx.MockTransport(async_handler), base_url="http://bdn.local"
        )
        client = AsyncHotLoadClient(
            http_client_override=async_http, request_timeout_sec=10.0, max_retries=0
        )
        with pytest.raises(HotLoadTimeoutError):
            await client.attach(SOURCE, target="probe")
    else:

        def sync_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(202, stream=SlowSyncBody())

        sync_http = httpx.Client(
            transport=httpx.MockTransport(sync_handler), base_url="http://bdn.local"
        )
        sync = HotLoadClient(
            http_client_override=sync_http, request_timeout_sec=10.0, max_retries=0
        )
        with pytest.raises(HotLoadTimeoutError):
            sync.attach(SOURCE, target="probe")


def test_callable_cancel_polls_during_long_retry_after_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sleep)

    busy = Reply(503, {**UNAVAILABLE.body, "retry_after_sec": 30})
    fake = FakeTransport([busy, Reply(202, COMMITTED)])

    with pytest.raises(HotLoadCommitTimeoutError) as raised:
        sync_client(fake, max_retries=2).commit(
            WRITABLE_ID, timeout_sec=60.0, cancel=lambda: now[0] >= 0.25
        )

    assert isinstance(raised.value.__cause__, HotLoadTimeoutError)
    assert "cancelled" in str(raised.value.__cause__)
    assert now[0] == pytest.approx(0.3)
    assert sleeps and all(s <= 0.1 for s in sleeps)
    assert len(fake.requests) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_bounded_request_decodes_gzip_response(asynchronous: bool) -> None:
    compressed = gzip.compress(json.dumps(READY_ATTACHMENT).encode())
    headers = {
        "Content-Encoding": "gzip",
        "Content-Length": str(len(compressed)),
    }

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                202, headers=headers, stream=httpx.ByteStream(compressed)
            )

        client = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(async_handler),
                base_url="http://bdn.local",
            )
        )
        attachment = await client.attach(SOURCE, target="probe")
    else:

        def sync_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                202, headers=headers, stream=httpx.ByteStream(compressed)
            )

        sync = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(sync_handler), base_url="http://bdn.local"
            )
        )
        attachment = sync.attach(SOURCE, target="probe")

    assert attachment.id == ATTACHMENT_ID


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_commit_final_poll_at_deadline_keeps_committed_answer(
    asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    def sync_sleep(seconds: float) -> None:
        now[0] += seconds

    async def async_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sync_sleep)
    monkeypatch.setattr("baseten.bdn.hotload._client.asyncio.sleep", async_sleep)

    polls = 0

    def build_reply(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "POST":
            return httpx.Response(202, json=COMMITTING)
        polls += 1
        if polls == 1:
            return httpx.Response(
                200, json={**WRITABLE_ATTACHMENT, "write": COMMITTING}
            )
        # Final poll completes slightly past the 0.25s deadline with COMMITTED.
        now[0] += 0.001
        return httpx.Response(200, json={**WRITABLE_ATTACHMENT, "write": COMMITTED})

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return build_reply(request)

        client = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(async_handler),
                base_url="http://bdn.local",
            ),
            retry_interval_sec=0,
        )
        version = await client.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=0.25)
    else:
        sync = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(build_reply), base_url="http://bdn.local"
            ),
            retry_interval_sec=0,
        )
        version = sync.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=0.25)

    assert version == VERSION
    assert polls == 2


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_client_rejects_nan_timeouts_and_intervals(asynchronous: bool) -> None:
    nan = float("nan")
    with pytest.raises(ValueError, match="request_timeout_sec"):
        HotLoadClientOptions(request_timeout_sec=nan)
    with pytest.raises(ValueError, match="retry_interval_sec"):
        HotLoadClientOptions(retry_interval_sec=nan)

    fake = FakeTransport([Reply(202, COMMITTED)])
    if asynchronous:
        client = async_client(fake)
        with pytest.raises(ValueError, match="timeout_sec"):
            await client.commit(WRITABLE_ID, timeout_sec=nan)
        with pytest.raises(ValueError, match="poll_interval_sec"):
            await client.commit(WRITABLE_ID, poll_interval_sec=nan)
    else:
        sync = sync_client(fake)
        with pytest.raises(ValueError, match="timeout_sec"):
            sync.commit(WRITABLE_ID, timeout_sec=nan)
        with pytest.raises(ValueError, match="poll_interval_sec"):
            sync.commit(WRITABLE_ID, poll_interval_sec=nan)
    assert fake.requests == []


async def test_async_commit_propagates_task_cancellation() -> None:
    polled = asyncio.Event()
    polls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "POST":
            return httpx.Response(202, json=COMMITTING)
        polls += 1
        polled.set()
        return httpx.Response(200, json={**WRITABLE_ATTACHMENT, "write": COMMITTING})

    client = AsyncHotLoadClient(
        http_client_override=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        retry_interval_sec=0,
    )
    start = time.monotonic()
    task = asyncio.create_task(
        client.commit(WRITABLE_ID, timeout_sec=30.0, poll_interval_sec=5.0)
    )
    await asyncio.wait_for(polled.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert polls == 1
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_commit_non_final_poll_bounds_slow_response_body(
    asynchronous: bool, clock: list[float]
) -> None:
    payload = json.dumps({**WRITABLE_ATTACHMENT, "write": COMMITTED}).encode()

    class SlowSyncPoll(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield payload[:10]
            clock[0] += 1.5
            yield payload[10:]

    class SlowAsyncPoll(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield payload[:10]
            clock[0] += 1.5
            yield payload[10:]

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(202, json=COMMITTING)
            return httpx.Response(200, stream=SlowAsyncPoll())

        client = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(async_handler),
                base_url="http://bdn.local",
            ),
            retry_interval_sec=0,
        )
        with pytest.raises(HotLoadCommitTimeoutError):
            await client.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=1.0)
    else:

        def sync_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(202, json=COMMITTING)
            return httpx.Response(200, stream=SlowSyncPoll())

        sync = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(sync_handler), base_url="http://bdn.local"
            ),
            retry_interval_sec=0,
        )
        with pytest.raises(HotLoadCommitTimeoutError):
            sync.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=1.0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_commit_timeout_exceeding_request_timeout_is_not_clamped(
    asynchronous: bool, clock: list[float]
) -> None:
    seen_read_timeouts: list[tuple[str, float]] = []

    def build_reply(request: httpx.Request) -> httpx.Response:
        seen_read_timeouts.append(
            (request.method, request.extensions["timeout"]["read"])
        )
        if request.method == "POST":
            return httpx.Response(202, json=COMMITTING)
        return httpx.Response(200, json={**WRITABLE_ATTACHMENT, "write": COMMITTED})

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return build_reply(request)

        client = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(async_handler),
                base_url="http://bdn.local",
            ),
            request_timeout_sec=5.0,
            retry_interval_sec=0,
        )
        version = await client.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0)
    else:
        sync = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(build_reply), base_url="http://bdn.local"
            ),
            request_timeout_sec=5.0,
            retry_interval_sec=0,
        )
        version = sync.commit(WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0)

    assert version == VERSION
    assert seen_read_timeouts == [
        ("POST", pytest.approx(30.0)),
        ("GET", pytest.approx(10.0)),
    ]


def test_cancel_type_alias_is_private() -> None:
    from baseten.bdn.hotload import _client

    assert not hasattr(_client, "Cancel")
    assert hasattr(_client, "_Cancel")


if sys.platform != "win32":

    class _ThreadingUnixHTTPServer(
        socketserver.ThreadingMixIn, socketserver.UnixStreamServer
    ):
        daemon_threads = True
        allow_reuse_address = True


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_unix_socket_slow_body_aborts_at_deadline(
    asynchronous: bool, hotload_socket: Path
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    sock_path = hotload_socket
    stop = threading.Event()
    payload = json.dumps(READY_ATTACHMENT).encode()

    class SlowBodyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(0, len(payload), 4):
                    if stop.is_set():
                        return
                    self.wfile.write(payload[i : i + 4])
                    self.wfile.flush()
                    if stop.wait(0.03):
                        return
            except OSError:
                return

    server = _ThreadingUnixHTTPServer(str(sock_path), SlowBodyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        start = time.monotonic()
        if asynchronous:
            async with AsyncHotLoadClient(
                socket_path=sock_path, request_timeout_sec=0.15, max_retries=0
            ) as client:
                with pytest.raises(HotLoadTimeoutError):
                    await client.attach(SOURCE, target="probe")
        else:
            with (
                HotLoadClient(
                    socket_path=sock_path, request_timeout_sec=0.15, max_retries=0
                ) as sync,
                pytest.raises(HotLoadTimeoutError),
            ):
                sync.attach(SOURCE, target="probe")
        elapsed = time.monotonic() - start
        assert elapsed < 0.8
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_unix_socket_commit_final_poll_succeeds_after_deadline(
    asynchronous: bool, hotload_socket: Path
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    sock_path = hotload_socket
    polls = 0

    class FinalPollHandler(http.server.BaseHTTPRequestHandler):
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
                time.sleep(0.02)
                self._send_json(200, {**WRITABLE_ATTACHMENT, "write": COMMITTED})

    server = _ThreadingUnixHTTPServer(str(sock_path), FinalPollHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if asynchronous:
            async with AsyncHotLoadClient(
                socket_path=sock_path, request_timeout_sec=5.0, retry_interval_sec=0
            ) as client:
                version = await client.commit(
                    WRITABLE_ID,
                    tags=["epoch-5"],
                    timeout_sec=0.15,
                    poll_interval_sec=0.15,
                )
        else:
            with HotLoadClient(
                socket_path=sock_path, request_timeout_sec=5.0, retry_interval_sec=0
            ) as sync:
                version = sync.commit(
                    WRITABLE_ID,
                    tags=["epoch-5"],
                    timeout_sec=0.15,
                    poll_interval_sec=0.15,
                )
        assert version == VERSION
        assert polls == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_send_bounded_aborts_mid_read_when_cancelled() -> None:
    cancel = threading.Event()
    chunks_sent = 0

    class DripStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            nonlocal chunks_sent
            chunks_sent += 1
            yield b'{"state":'
            cancel.set()
            chunks_sent += 1
            yield b'"committing"'
            chunks_sent += 1
            yield b"}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, stream=DripStream())

    client = HotLoadClient(
        http_client_override=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://bdn.local"
        ),
        max_retries=0,
    )

    with pytest.raises(HotLoadCommitTimeoutError) as raised:
        client.commit(WRITABLE_ID, timeout_sec=10.0, cancel=cancel)

    assert isinstance(raised.value.__cause__, HotLoadTimeoutError)
    assert "cancelled" in str(raised.value.__cause__)
    assert chunks_sent == 2


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_retry_pause_honours_overall_timeout_above_request_timeout(
    asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sync_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    async def async_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sync_sleep)
    monkeypatch.setattr("baseten.bdn.hotload._client.asyncio.sleep", async_sleep)

    busy = Reply(503, {**UNAVAILABLE.body, "retry_after_sec": 10.0})
    fake = FakeTransport([busy, Reply(202, COMMITTED)])

    if asynchronous:
        version = await async_client(fake, request_timeout_sec=2.0).commit(
            WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0
        )
    else:
        version = sync_client(fake, request_timeout_sec=2.0).commit(
            WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0
        )

    assert version == VERSION
    assert sleeps == [pytest.approx(10.0)]

    # A hint exceeding the overall timeout still aborts immediately without sleeping.
    sleeps.clear()
    too_long = FakeTransport(
        [Reply(503, {**UNAVAILABLE.body, "retry_after_sec": 60.0})]
    )
    with pytest.raises(HotLoadAPIError) as raised:
        if asynchronous:
            await async_client(too_long, request_timeout_sec=2.0).commit(
                WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0
            )
        else:
            sync_client(too_long, request_timeout_sec=2.0).commit(
                WRITABLE_ID, tags=["epoch-5"], timeout_sec=30.0
            )
    assert raised.value.code == "UNAVAILABLE"
    assert sleeps == []


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("scenario", ["late-headers", "drip-then-stall"])
async def test_unix_socket_stalled_body_stays_within_deadline(
    asynchronous: bool, scenario: str, hotload_socket: Path
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    sock_path = hotload_socket
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    stop = threading.Event()

    def serve() -> None:
        srv.settimeout(0.1)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            with conn:
                conn.recv(4096)
                if scenario == "late-headers":
                    if stop.wait(0.20):
                        return
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 500\r\n\r\n"
                    )
                else:
                    if stop.wait(0.04):
                        return
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 500\r\n\r\n"
                    )
                    if stop.wait(0.16):
                        return
                    try:
                        conn.sendall(b'{"id":')
                    except OSError:
                        return
                stop.wait(2.0)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        start = time.monotonic()
        if asynchronous:
            async with AsyncHotLoadClient(
                socket_path=sock_path, request_timeout_sec=0.30, max_retries=0
            ) as client:
                with pytest.raises(HotLoadTimeoutError):
                    await client.attach(SOURCE, target="probe")
        else:
            with (
                HotLoadClient(
                    socket_path=sock_path, request_timeout_sec=0.30, max_retries=0
                ) as sync,
                pytest.raises(HotLoadTimeoutError),
            ):
                sync.attach(SOURCE, target="probe")
        elapsed = time.monotonic() - start
        assert elapsed < 0.45, f"deadline overrun: {elapsed:.3f}s for 0.30s timeout"
    finally:
        stop.set()
        srv.close()
        thread.join(timeout=5.0)


def _read_http_request(conn: socket.socket, stop: threading.Event) -> bytes:
    buf = b""
    conn.settimeout(0.2)
    while b"\r\n\r\n" not in buf:
        if stop.is_set():
            return b""
        try:
            chunk = conn.recv(4096)
        except TimeoutError:
            continue
        if not chunk:
            return b""
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    content_length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            content_length = int(value.strip())
    while len(rest) < content_length:
        if stop.is_set():
            return b""
        try:
            chunk = conn.recv(4096)
        except TimeoutError:
            continue
        if not chunk:
            return b""
        rest += chunk
    return head


def test_unix_socket_cancel_during_body_read_raises_cancellation_not_timeout_or_swap_in_flight(
    hotload_socket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    from baseten.bdn.hotload import _client as hotload_client_mod

    monkeypatch.setattr(hotload_client_mod, "_IN_FLIGHT_POLL_INTERVAL_SEC", 0.01)

    sock_path = hotload_socket
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    stop = threading.Event()
    mode = "stalled-body"
    headers_sent = threading.Event()
    req_count = 0
    lock = threading.Lock()

    def handle(conn: socket.socket) -> None:
        nonlocal req_count
        with conn:
            while not stop.is_set():
                head = _read_http_request(conn, stop)
                if not head:
                    return
                with lock:
                    req_count += 1
                    n = req_count
                if mode == "swap-then-stall" and n == 1:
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
                    continue
                conn.sendall(
                    b"HTTP/1.1 202 Accepted\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                )
                headers_sent.set()
                stop.wait(5.0)
                return

    def serve() -> None:
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        # Exercise both the client's own Unix transport and an override client
        # (so _bound_network_read itself is covered directly).
        for use_override in (False, True):
            headers_sent.clear()
            cancel = threading.Event()

            def trigger(ev: threading.Event = cancel) -> None:
                headers_sent.wait(2.0)
                time.sleep(0.03)
                ev.set()

            canceller = threading.Thread(target=trigger, daemon=True)
            canceller.start()
            override = (
                httpx.Client(
                    transport=httpx.HTTPTransport(uds=str(sock_path)),
                    base_url="http://bdn.local",
                )
                if use_override
                else None
            )
            try:
                with HotLoadClient(
                    socket_path=sock_path,
                    request_timeout_sec=5.0,
                    max_retries=0,
                    http_client_override=override,
                ) as client:
                    start = time.monotonic()
                    with pytest.raises(HotLoadTimeoutError) as raised:
                        client._attach(
                            SOURCE,
                            target="probe",
                            deadline=time.monotonic() + 5.0,
                            cancel=cancel,
                        )
                    elapsed = time.monotonic() - start
            finally:
                if override is not None:
                    override.close()
                canceller.join(timeout=2.0)

            assert elapsed < 0.5
            assert raised.value.__cause__ is None
            assert "cancelled" in str(raised.value)
            assert "timed out" not in str(raised.value)

        # After a prior SWAP_IN_FLIGHT, cancel must not surface stale SWAP_IN_FLIGHT.
        mode = "swap-then-stall"
        req_count = 0
        headers_sent.clear()
        cancel_swap = threading.Event()

        def trigger_swap() -> None:
            headers_sent.wait(2.0)
            time.sleep(0.03)
            cancel_swap.set()

        canceller = threading.Thread(target=trigger_swap, daemon=True)
        canceller.start()
        try:
            with (
                HotLoadClient(
                    socket_path=sock_path,
                    request_timeout_sec=5.0,
                    max_retries=0,
                    retry_interval_sec=0.0,
                ) as client,
                pytest.raises(HotLoadTimeoutError) as raised_swap,
            ):
                client._attach(
                    SOURCE,
                    target="probe",
                    deadline=time.monotonic() + 5.0,
                    cancel=cancel_swap,
                )
        finally:
            canceller.join(timeout=2.0)

        assert raised_swap.value.__cause__ is None
        assert "cancelled" in str(raised_swap.value)
    finally:
        stop.set()
        srv.close()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stall", ["headers", "body"])
async def test_unix_socket_commit_final_poll_bounded_by_grace_and_request_timeout(
    asynchronous: bool, stall: str, hotload_socket: Path
) -> None:
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")

    sock_path = hotload_socket
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    stop = threading.Event()
    get_count = 0
    lock = threading.Lock()

    def handle(conn: socket.socket) -> None:
        nonlocal get_count
        with conn:
            while not stop.is_set():
                head = _read_http_request(conn, stop)
                if not head:
                    return
                first_line = head.split(b"\r\n", 1)[0]
                if first_line.startswith(b"POST "):
                    raw = json.dumps(COMMITTING).encode()
                    conn.sendall(
                        b"HTTP/1.1 202 Accepted\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(raw)}\r\n\r\n".encode()
                        + raw
                    )
                    continue
                with lock:
                    get_count += 1
                    n = get_count
                if n == 1:
                    raw = json.dumps(
                        {**WRITABLE_ATTACHMENT, "write": COMMITTING}
                    ).encode()
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(raw)}\r\n\r\n".encode()
                        + raw
                    )
                    continue
                if stall == "headers":
                    stop.wait(0.8)
                    return
                if stop.wait(0.08):
                    return
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                )
                stop.wait(0.8)
                return

    def serve() -> None:
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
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
                ) as sync,
                pytest.raises(HotLoadCommitTimeoutError),
            ):
                sync.commit(WRITABLE_ID, timeout_sec=0.1, poll_interval_sec=0.1)
        elapsed = time.monotonic() - start

        assert get_count >= 2
        assert 0.25 <= elapsed < 0.55, (
            f"final poll outside grace/request_timeout_sec bound: {elapsed:.3f}s"
        )
    finally:
        stop.set()
        srv.close()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_commit_final_poll_uses_small_grace_below_large_request_timeout(
    asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    def sync_sleep(seconds: float) -> None:
        now[0] += seconds

    async def async_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("baseten.bdn.hotload._client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("baseten.bdn.hotload._client.time.sleep", sync_sleep)
    monkeypatch.setattr("baseten.bdn.hotload._client.asyncio.sleep", async_sleep)

    seen_get_timeouts: list[float] = []

    def build_reply(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=COMMITTING)
        seen_get_timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={**WRITABLE_ATTACHMENT, "write": COMMITTING})

    if asynchronous:

        async def async_handler(request: httpx.Request) -> httpx.Response:
            return build_reply(request)

        client = AsyncHotLoadClient(
            http_client_override=httpx.AsyncClient(
                transport=httpx.MockTransport(async_handler),
                base_url="http://bdn.local",
            ),
            request_timeout_sec=600.0,
            retry_interval_sec=0.0,
        )
        with pytest.raises(HotLoadCommitTimeoutError):
            await client.commit(WRITABLE_ID, timeout_sec=0.25, poll_interval_sec=0.25)
    else:
        sync = HotLoadClient(
            http_client_override=httpx.Client(
                transport=httpx.MockTransport(build_reply), base_url="http://bdn.local"
            ),
            request_timeout_sec=600.0,
            retry_interval_sec=0.0,
        )
        with pytest.raises(HotLoadCommitTimeoutError):
            sync.commit(WRITABLE_ID, timeout_sec=0.25, poll_interval_sec=0.25)

    assert len(seen_get_timeouts) == 2
    # Final post-deadline poll uses a small grace, never _LOOKUP_TIMEOUT_SEC (10s).
    assert seen_get_timeouts[1] <= 2.0
