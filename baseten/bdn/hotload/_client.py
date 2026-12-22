"""Clients for the pod-local BDN Hot Load API.

Hot Load gives an opted-in model pod a front door at ``/bdn``: the Unix socket
``/bdn/hotload.sock`` and the directory ``/bdn/mounts``. An attach names a BDN
volume ref and a target directory name; the node resolves the ref to an
immutable version, binds it at ``/bdn/mounts/<target>``, and only then
answers, so a successful attach is usable as soon as it returns. A read
attach is a read-only view. A writable attach seeds a writable mount from the
version, and a commit publishes what the pod wrote as a new version.

Wire contract (HTTP+JSON over the socket):

* ``POST /v1/hotload/volumes`` with ``{"source", "target", "include"?,
  "exclude"?}``, or ``{"mode": "writable", "source", "target", ...}`` with
  the write fields, and a required ``Idempotency-Key`` header answers ``202``
  with the attachment. The same key with the same body replays the stored
  attachment; the same key with a different body is ``409``.
* A ``POST`` on a target the pod already holds, with another ref of the same
  volume and the same filters, moves that attachment to the version the ref
  names and answers with it: same ``id`` and ``path``, new ``pinned_source``.
  Anything else on a held target is ``409 TARGET_IN_USE``. ``409
  SWAP_IN_FLIGHT`` (retryable) means the move is still coming up.
* ``POST /v1/hotload/volumes/{id}:commit`` with ``{"tags"?, "update_head"?,
  "expect"?}`` and an ``Idempotency-Key`` answers ``202`` with the mount's
  ``write`` block. The same key replays the first answer.
* ``GET /v1/hotload/volumes`` answers ``{"volumes": [...]}``.
* ``GET`` / ``DELETE /v1/hotload/volumes/{id}`` read or detach one attachment.
  Only this ``GET`` carries a writable attachment's ``write`` block.
* ``GET /healthz`` answers ``204``.
* Errors carry ``{"code", "message", "retryable", "retry_after_sec"?}``, and
  may carry a ``Retry-After`` header.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from baseten.bdn._useragent import user_agent
from baseten.bdn.hotload._models import (
    AttachmentState,
    CommittedVersion,
    ErrorBody,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadCommitError,
    HotLoadCommitTimeoutError,
    HotLoadConnectionError,
    HotLoadError,
    HotLoadProtocolError,
    HotLoadTimeoutError,
    VolumeAttachment,
    WriteState,
    WriteStatus,
)

DEFAULT_SOCKET_PATH = Path("/bdn/hotload.sock")
DEFAULT_REQUEST_TIMEOUT_SEC = 600.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_INTERVAL_SEC = 0.1

_Cancel = threading.Event | Callable[[], bool]

# httpx requires an absolute URL even when the transport is a Unix socket; the
# host is never resolved, so any stable placeholder works.
SOCKET_BASE_URL = "http://bdn.local"
# A local socket connects at once or not at all. Without this bound the async
# transport spins on a full listen backlog until the read timeout expires.
_CONNECT_TIMEOUT_SEC = 5.0
# Reads are in-memory lookups on the daemon; only attach and detach touch mounts.
_LOOKUP_TIMEOUT_SEC = 10.0

_VOLUMES_PATH = "/v1/hotload/volumes"
_HEALTH_PATH = "/healthz"
_IDEMPOTENCY_HEADER = "Idempotency-Key"
_RETRY_AFTER_HEADER = "Retry-After"
# ASCII digits only: str.isdigit() also takes digits float() refuses, like "²".
_DELAY_SECONDS = re.compile(r"[0-9]+")
# How often a commit wait reads the mount's write status. Each read is a
# GET the daemon answers from the mount's control socket.
_COMMIT_POLL_INTERVAL_SEC = 1.0
# Small grace for the final post-deadline commit poll, capped by request_timeout_sec.
_FINAL_COMMIT_POLL_GRACE_SEC = 1.0
# Daemon ids are `vol_` followed by a ULID; anything else never names an
# attachment, and `.`/`?`/`#` would be reinterpreted by URL parsing.
_ATTACHMENT_ID = re.compile(r"[A-Za-z0-9_-]+")
_INTERRUPTED_HINT = (
    " The daemon may have finished or abandoned it; an abandoned attach stays listed"
    " as FAILED and holds its target until detached. Inspect list_attachments before"
    " retrying."
)
_COMMIT_INTERRUPTED_HINT = (
    " The commit may have started on the node. Call commit again with the"
    " error's idempotency_key to wait for it without starting another."
)
# The daemon takes 1 to 256 ASCII bytes; a header value also refuses controls.
_IDEMPOTENCY_KEY = re.compile(r"[\x21-\x7e][\x20-\x7e]{0,254}[\x21-\x7e]|[\x21-\x7e]")


# The daemon answers a move to another version this way when its own wait ran
# out with the version still coming up; the same request answers once it has.
_IN_FLIGHT_CODE = "SWAP_IN_FLIGHT"
# While the move runs the daemon gives that answer at once, and each ask
# makes it query the mount, so the client asks no faster than this.
_IN_FLIGHT_POLL_INTERVAL_SEC = 1.0

_ModelT = TypeVar("_ModelT", bound=BaseModel)


@dataclass(frozen=True)
class HotLoadClientOptions:
    """Options for :class:`HotLoadClient` and :class:`AsyncHotLoadClient`."""

    socket_path: Path = DEFAULT_SOCKET_PATH
    """The pod's Hot Load socket."""

    request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC
    """Bound on one attach or detach. An attach resolves the source, acquires
    the shared view, and binds it before answering, so this bounds a cold
    attach, not a round trip. For an attach it bounds the whole call: its
    retries, and the time it keeps asking while a move to another version is
    still in flight. Reads use a short fixed bound."""

    max_retries: int = DEFAULT_MAX_RETRIES
    """Retries after the first attempt, for failures that are safe to repeat."""

    retry_interval_sec: float = DEFAULT_RETRY_INTERVAL_SEC
    """Pause between attempts. When the daemon asks for a longer wait, as a
    ``CLAIM_HELD`` attach does for up to the holder's 300 s lease, the client
    waits that long instead, up to *request_timeout_sec* per pause."""

    def __post_init__(self) -> None:
        if not math.isfinite(self.request_timeout_sec) or self.request_timeout_sec <= 0:
            raise ValueError("request_timeout_sec must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if not math.isfinite(self.retry_interval_sec) or self.retry_interval_sec < 0:
            raise ValueError("retry_interval_sec must not be negative")


class HotLoadClient:
    """Synchronous client for one pod's Hot Load socket.

    Usable as a context manager; exiting closes the HTTP client and nothing
    else. Attachments belong to the pod, not to this object, and stay mounted
    until :meth:`detach` or pod teardown.
    """

    def __init__(
        self,
        *,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_interval_sec: float = DEFAULT_RETRY_INTERVAL_SEC,
        http_client_override: httpx.Client | None = None,
        close_http_client_on_close: bool | None = None,
    ) -> None:
        """Create a synchronous Hot Load client.

        Args:
            socket_path: The pod's Hot Load socket.
            request_timeout_sec: Bound on one attach or detach; see
                :attr:`HotLoadClientOptions.request_timeout_sec`.
            max_retries: Retries after the first attempt.
            retry_interval_sec: Pause between attempts.
            http_client_override: Pre-configured httpx client. The caller owns
                its transport, base URL, and headers; timeouts are still set
                per request from *request_timeout_sec*.
            close_http_client_on_close: Whether :meth:`close` closes the HTTP
                client. Defaults to ``True`` for a client created here and
                ``False`` for *http_client_override*.
        """
        self._options = HotLoadClientOptions(
            socket_path=Path(socket_path),
            request_timeout_sec=request_timeout_sec,
            max_retries=max_retries,
            retry_interval_sec=retry_interval_sec,
        )
        self._http_client = (
            _unix_socket_client(
                self._options.socket_path, timeout_sec=request_timeout_sec
            )
            if http_client_override is None
            else http_client_override
        )
        self.close_http_client_on_close = (
            http_client_override is None
            if close_http_client_on_close is None
            else close_http_client_on_close
        )

    @property
    def options(self) -> HotLoadClientOptions:
        """The options this client was constructed with."""
        return self._options

    @property
    def http_client(self) -> httpx.Client:
        """The underlying httpx client."""
        return self._http_client

    def attach(
        self,
        source: str,
        *,
        target: str,
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        update_policy: Literal["pinned", "watch"] | None = None,
        mode: Literal["read", "writable"] = "read",
        tag: str | None = None,
        if_missing: Literal["empty"] | None = None,
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
        privileged_xattrs: bool = False,
    ) -> VolumeAttachment:
        """Attach ``source`` at ``/bdn/mounts/<target>`` and return it once usable.

        Each call mints one idempotency key and reuses it across its own
        retries, so a retried request cannot attach the same volume twice.

        If this pod already holds *target* with an attachment of the same
        volume and the same filters, the call moves that attachment to the
        version *source* names instead of failing. The attachment keeps its
        ``id`` and ``path``, and the directory is never empty in between.
        Files already open keep reading the version they were opened on.
        A tag is resolved again on every call, so repeating the same *source*
        follows a tag that has moved. Compare ``pinned_source`` before and
        after to see whether the version changed.

        With ``mode="writable"`` the attachment is a writable mount seeded
        from *source*. Writes under its path are published as a new version
        by :meth:`commit`. Detaching it discards anything not yet committed.
        The arguments after *mode* apply only to a writable attach, and
        *include* and *exclude* only to a read attach, since a commit
        publishes the whole tree. ``None`` leaves a field to the daemon's
        default.

        Args:
            source: A BDN volume ref, ``bdn:<namespace>/<volume>`` optionally
                pinned with ``@<digest>`` or ``:<tag>``. Paths inside a volume
                are not accepted; narrow with *include* instead.
            target: One directory name below ``/bdn/mounts``: letters, digits,
                ``.``, ``_``, ``-``, starting alphanumeric, at most 128 bytes.
                Each name holds one attachment at a time.
            include: Glob filters selecting the files to materialize.
            exclude: Glob filters removing files from the selection.
            update_policy: ``"watch"`` follows a read-only tag or head;
                ``"pinned"`` disables watching and keeps the current version
                when the same source and target are already watched. ``None``
                omits the field, leaving the daemon's default of ``"pinned"``.
                Watching requires daemon support and rejects digest sources.
                Disabling waits for an in-flight swap; retry a retryable
                ``SWAP_IN_FLIGHT`` error without assuming the policy changed.
            mode: ``"read"`` for a read-only view, ``"writable"`` for a
                writable mount. Writable needs the pod's ``write`` grant on
                the namespace as well as ``read`` on *source*.
            tag: The tag the writer means to publish. It names the recovery
                tag, ``<tag>-recovery-<uid8>``, so it is at most 110 bytes.
            if_missing: ``"empty"`` mounts an empty tree when *source*, a tag
                or head, does not resolve; the first commit creates it.
                Without it a missing source is ``SOURCE_RESOLUTION_FAILED``.
            claim_key: The upload claim an empty seed takes, so one writer of
                a missing source is elected. Defaults to *tag* on the daemon.
                Another pod holding it is ``CLAIM_HELD``.
            on_abort: What uncommitted writes become if the pod goes away:
                ``"recover"`` (the daemon's default) commits them under the
                recovery tag, ``"discard"`` drops them.
            recovery_ttl_sec: How long a recovery version lives. Seven days
                when ``None``.
            durability: What ``fsync`` promises on the mount. ``"fsync"``
                (the daemon's default) keeps synced bytes across a mount
                crash. ``"commit"`` makes ``fsync`` return at once, and only
                a commit is durable.
            write_buffer_bytes: Unsealed bytes the mount may hold before a
                write waits, at least two chunks. Required on nodes that
                bound each pod's write buffers (``WRITE_BUFFER_REQUIRED``).
            privileged_xattrs: Whether ``trusted.*``, ``security.*`` and
                ``system.*`` xattrs may be set.

        Warns:
            UserWarning: Watching was requested, but the ready attachment's
                policy is missing or ``"pinned"``. The attachment is returned
                normally; no detach or retry is attempted.

        Raises:
            ValueError: A write argument with ``mode="read"``, or *include* or
                *exclude* with ``mode="writable"``, an unknown update policy,
                or ``update_policy="watch"`` with ``mode="writable"``.
            HotLoadAttachError: The daemon answered with a ``FAILED``
                attachment, which still holds the target; detach it first.
            HotLoadAPIError: The daemon rejected the request. On a held
                target, ``TARGET_IN_USE`` means *source* names another volume
                or the filters differ; detach first. ``SWAP_IN_FLIGHT`` means
                a move was still coming up when the request timeout ran out.
            HotLoadTimeoutError: No answer within the request timeout. The
                attach may have completed or been abandoned on the node;
                check :meth:`list_attachments`.
        """
        return self._attach(
            source,
            target=target,
            include=include,
            exclude=exclude,
            update_policy=update_policy,
            mode=mode,
            tag=tag,
            if_missing=if_missing,
            claim_key=claim_key,
            on_abort=on_abort,
            recovery_ttl_sec=recovery_ttl_sec,
            durability=durability,
            write_buffer_bytes=write_buffer_bytes,
            privileged_xattrs=privileged_xattrs,
            deadline=_deadline(self._options, None),
        )

    def _attach(
        self,
        source: str,
        *,
        target: str,
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        update_policy: Literal["pinned", "watch"] | None = None,
        mode: Literal["read", "writable"] = "read",
        tag: str | None = None,
        if_missing: Literal["empty"] | None = None,
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
        privileged_xattrs: bool = False,
        deadline: float,
        stop_on_codes: frozenset[str] = frozenset(),
        cancel: _Cancel | None = None,
        stacklevel: int = 4,
    ) -> VolumeAttachment:
        request = _attach_request(
            source,
            target,
            include,
            exclude,
            update_policy=update_policy,
            mode=mode,
            tag=tag,
            if_missing=if_missing,
            claim_key=claim_key,
            on_abort=on_abort,
            recovery_ttl_sec=recovery_ttl_sec,
            durability=durability,
            write_buffer_bytes=write_buffer_bytes,
            privileged_xattrs=privileged_xattrs,
        )
        body = self._request(
            "POST",
            _VOLUMES_PATH,
            json=request,
            headers={_IDEMPOTENCY_HEADER: uuid.uuid4().hex},
            deadline=deadline,
            stop_on_codes=stop_on_codes,
            cancel=cancel,
        )
        return _ready_attachment(
            _parse(VolumeAttachment, body), update_policy, stacklevel=stacklevel
        )

    def commit(
        self,
        attachment_id: str,
        *,
        tags: Sequence[str] = (),
        update_head: bool = False,
        expect: Mapping[str, str | None] | None = None,
        timeout_sec: float | None = None,
        idempotency_key: str | None = None,
        poll_interval_sec: float | None = None,
        cancel: threading.Event | Callable[[], bool] | None = None,
    ) -> CommittedVersion:
        """Publish a writable attachment's writes and return the version.

        Waits until the origin holds the version. The mount keeps serving
        reads and writes meanwhile, and what is written after the call
        belongs to the next commit. A commit with nothing written since the
        last one publishes the same tree under the new tags.

        A call that raises :class:`HotLoadCommitTimeoutError` may still have
        started the commit. Call again with the same arguments and the
        error's ``idempotency_key`` to wait for it; the daemon answers the
        commit that ran or is running, and starts it only if it never saw it.

        The mount reports only its latest commit, and that report names no
        commit. Resume before starting another commit on the attachment. A
        resumed call that finds a version without one of its *tags* raises
        rather than return the later commit's version, but with no tags, or
        with the same tags on both, it cannot tell them apart.

        Args:
            attachment_id: A writable attachment's id.
            tags: Tags to set on the version. ``head`` is not a tag; use
                *update_head*.
            update_head: Whether the version becomes the volume's head.
            expect: Where each ref the commit moves is expected to point,
                keyed by tag name or ``"head"``: a ``b3:`` digest, or
                ``None`` for a ref that must not exist yet. The mount fills
                in the ref its source names; every other moved ref needs an
                entry (``INVALID_COMMIT``). A ref that moved fails the commit
                with ``REF_MOVED``.
            timeout_sec: Bound on the whole call, the commit request and the
                wait for the version. Defaults to the client's request
                timeout.
            idempotency_key: The key the commit is sent under, 1 to 256
                ASCII characters. A fresh one when ``None``. Pass the key
                from a :class:`HotLoadCommitTimeoutError` to resume.
            poll_interval_sec: Pause between status polls while waiting for
                the commit to settle. Clamped to the remaining deadline.
            cancel: Optional :class:`threading.Event` or zero-arg predicate
                returning ``True`` to abort waiting early. Checked between
                reads and after response headers arrive, so it cannot interrupt
                a request still waiting for headers (bounded by the request
                timeout).

        Raises:
            HotLoadCommitError: The mount reported the commit ``FAILED``, the
                attachment itself turned ``FAILED`` during the wait, or the
                mount reports a later commit's version.
            HotLoadCommitTimeoutError: The call ran out of time, was cancelled,
                or its request was cut off. The commit may continue on the
                node.
            HotLoadAPIError: The daemon refused the commit, e.g.
                ``NOT_WRITABLE`` or ``INVALID_TAG``.
        """
        return self._commit(
            attachment_id,
            tags=tags,
            update_head=update_head,
            expect=expect,
            deadline=_deadline(self._options, timeout_sec),
            idempotency_key=idempotency_key,
            poll_interval_sec=poll_interval_sec,
            cancel=cancel,
        )

    def _commit(
        self,
        attachment_id: str,
        *,
        tags: Sequence[str] = (),
        update_head: bool = False,
        expect: Mapping[str, str | None] | None = None,
        deadline: float,
        idempotency_key: str | None = None,
        poll_interval_sec: float | None = None,
        cancel: _Cancel | None = None,
    ) -> CommittedVersion:
        poll = _poll_interval(poll_interval_sec)
        key = _commit_key(idempotency_key)
        if _is_cancelled(cancel):
            raise _commit_cancelled(attachment_id, key)
        try:
            body = self._request(
                "POST",
                _commit_path(attachment_id),
                json=_commit_request(tags, update_head, expect),
                headers={_IDEMPOTENCY_HEADER: key},
                idempotent=True,
                deadline=deadline,
                cancel=cancel,
            )
        except (HotLoadTimeoutError, HotLoadConnectionError) as error:
            raise _commit_cut_off(attachment_id, key, error) from error
        version = _commit_outcome(attachment_id, _parse(WriteStatus, body), tags)
        if version is not None:
            return version
        return self._await_commit(
            attachment_id, key, tags, deadline, poll_interval_sec=poll, cancel=cancel
        )

    def list_attachments(self) -> list[VolumeAttachment]:
        """List this pod's attachments, including ``FAILED`` ones."""
        return self._list_attachments()

    def _list_attachments(
        self,
        *,
        deadline: float | None = None,
        max_retries: int | None = None,
        cancel: _Cancel | None = None,
    ) -> list[VolumeAttachment]:
        body = self._request(
            "GET",
            _VOLUMES_PATH,
            timeout_sec=_LOOKUP_TIMEOUT_SEC,
            max_retries=max_retries,
            deadline=deadline,
            cancel=cancel,
        )
        return _parse(_AttachmentList, body).volumes

    def get_attachment(self, attachment_id: str) -> VolumeAttachment:
        """Return one attachment by id, whatever its state."""
        body = self._request(
            "GET", _volume_path(attachment_id), timeout_sec=_LOOKUP_TIMEOUT_SEC
        )
        return _parse(VolumeAttachment, body)

    def detach(self, attachment_id: str) -> None:
        """Remove the attachment's bind from ``/bdn/mounts``. Returns once it is gone.

        A writable attachment's uncommitted writes are discarded first.
        """
        self._detach(attachment_id)

    def _detach(
        self,
        attachment_id: str,
        *,
        deadline: float | None = None,
        stop_on_codes: frozenset[str] = frozenset(),
        cancel: _Cancel | None = None,
    ) -> None:
        self._request(
            "DELETE",
            _volume_path(attachment_id),
            deadline=deadline,
            stop_on_codes=stop_on_codes,
            cancel=cancel,
        )

    def healthy(self) -> bool:
        """Whether the pod's Hot Load daemon answers on its socket right now.

        One short probe, no retries. Any failure, including the daemon
        reporting itself unavailable, reads as unhealthy.
        """
        try:
            self._request(
                "GET", _HEALTH_PATH, timeout_sec=_LOOKUP_TIMEOUT_SEC, max_retries=0
            )
        except HotLoadError:
            return False
        return True

    def close(self) -> None:
        """Close the HTTP client if this object owns it. Attachments are unaffected."""
        if self.close_http_client_on_close:
            self._http_client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _await_commit(
        self,
        attachment_id: str,
        key: str,
        tags: Sequence[str],
        deadline: float,
        *,
        poll_interval_sec: float,
        cancel: _Cancel | None = None,
    ) -> CommittedVersion:
        while True:
            if _is_cancelled(cancel):
                raise _commit_cancelled(attachment_id, key)
            write: WriteStatus | None = None
            failure: HotLoadError | None = None
            now = time.monotonic()
            final = now >= deadline
            poll_deadline = (
                now + _final_commit_poll_grace(self._options) if final else deadline
            )
            try:
                body = self._request(
                    "GET",
                    _volume_path(attachment_id),
                    timeout_sec=_LOOKUP_TIMEOUT_SEC,
                    max_retries=0 if final else None,
                    deadline=poll_deadline,
                    cancel=cancel,
                )
                write = _polled_write(_parse(VolumeAttachment, body), key)
            except HotLoadError as error:
                failure = _poll_failure(error)
            version = _commit_outcome(attachment_id, write, tags)
            if version is not None:
                return version
            if _is_cancelled(cancel):
                raise _commit_cancelled(attachment_id, key)
            _check_commit_deadline(attachment_id, key, deadline, failure)
            sleep_sec = min(poll_interval_sec, max(deadline - time.monotonic(), 0.0))
            if _sleep_or_cancel(sleep_sec, cancel):
                raise _commit_cancelled(attachment_id, key)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        idempotent: bool = False,
        deadline: float | None = None,
        stop_on_codes: frozenset[str] = frozenset(),
        cancel: _Cancel | None = None,
    ) -> bytes:
        attempts = _attempts(self._options, max_retries)
        attempt = 0
        in_flight: HotLoadAPIError | None = None
        while True:
            if _is_cancelled(cancel):
                raise HotLoadTimeoutError(
                    f"Hot Load {method} through {self._options.socket_path} was cancelled."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise HotLoadTimeoutError(
                    f"Hot Load {method} through {self._options.socket_path} ran out of time."
                )
            attempt += 1
            pause = self._options.retry_interval_sec
            timeout = _attempt_timeout(self._options, timeout_sec, deadline)
            try:
                response = _send_bounded(
                    self._http_client,
                    method,
                    path,
                    json=json,
                    headers=headers,
                    timeout=timeout,
                    deadline=deadline,
                    cancel=cancel,
                )
                return _classify_response(response)
            except httpx.HTTPError as error:
                if isinstance(error, httpx.TimeoutException) and _is_cancelled(cancel):
                    raise HotLoadTimeoutError(
                        f"Hot Load {method} through {self._options.socket_path} was cancelled."
                    ) from None
                if (
                    attempt == attempts
                    or not _retry_http_error(error, method, idempotent)
                    or _out_of_time(deadline, pause)
                ):
                    raise _request_failure(
                        error, method, self._options.socket_path, idempotent, in_flight
                    ) from error
            except HotLoadAPIError as error:
                waiting = _waits_out(error, deadline)
                pause = _retry_pause(
                    self._options, error, timeout_sec, deadline, waiting
                )
                if (
                    not error.retryable
                    or error.code in stop_on_codes
                    or _out_of_time(deadline, pause)
                ):
                    raise
                if waiting:
                    attempt -= 1
                    in_flight = error
                elif attempt == attempts:
                    raise
            if _sleep_or_cancel(pause, cancel):
                raise HotLoadTimeoutError(
                    f"Hot Load {method} through {self._options.socket_path} was cancelled."
                )


class AsyncHotLoadClient:
    """Asynchronous client for one pod's Hot Load socket.

    Same surface as :class:`HotLoadClient`; usable as an async context manager.
    """

    def __init__(
        self,
        *,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_interval_sec: float = DEFAULT_RETRY_INTERVAL_SEC,
        http_client_override: httpx.AsyncClient | None = None,
        close_http_client_on_close: bool | None = None,
    ) -> None:
        """Create an asynchronous Hot Load client. Arguments as :class:`HotLoadClient`."""
        self._options = HotLoadClientOptions(
            socket_path=Path(socket_path),
            request_timeout_sec=request_timeout_sec,
            max_retries=max_retries,
            retry_interval_sec=retry_interval_sec,
        )
        self._http_client = (
            _unix_socket_async_client(
                self._options.socket_path, timeout_sec=request_timeout_sec
            )
            if http_client_override is None
            else http_client_override
        )
        self.close_http_client_on_close = (
            http_client_override is None
            if close_http_client_on_close is None
            else close_http_client_on_close
        )

    @property
    def options(self) -> HotLoadClientOptions:
        """The options this client was constructed with."""
        return self._options

    @property
    def http_client(self) -> httpx.AsyncClient:
        """The underlying httpx client."""
        return self._http_client

    async def attach(
        self,
        source: str,
        *,
        target: str,
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        update_policy: Literal["pinned", "watch"] | None = None,
        mode: Literal["read", "writable"] = "read",
        tag: str | None = None,
        if_missing: Literal["empty"] | None = None,
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
        privileged_xattrs: bool = False,
    ) -> VolumeAttachment:
        """Attach ``source`` at ``/bdn/mounts/<target>``. See :meth:`HotLoadClient.attach`."""
        request = _attach_request(
            source,
            target,
            include,
            exclude,
            update_policy=update_policy,
            mode=mode,
            tag=tag,
            if_missing=if_missing,
            claim_key=claim_key,
            on_abort=on_abort,
            recovery_ttl_sec=recovery_ttl_sec,
            durability=durability,
            write_buffer_bytes=write_buffer_bytes,
            privileged_xattrs=privileged_xattrs,
        )
        body = await self._request(
            "POST",
            _VOLUMES_PATH,
            json=request,
            headers={_IDEMPOTENCY_HEADER: uuid.uuid4().hex},
            deadline=_deadline(self._options, None),
        )
        return _ready_attachment(_parse(VolumeAttachment, body), update_policy)

    async def commit(
        self,
        attachment_id: str,
        *,
        tags: Sequence[str] = (),
        update_head: bool = False,
        expect: Mapping[str, str | None] | None = None,
        timeout_sec: float | None = None,
        idempotency_key: str | None = None,
        poll_interval_sec: float | None = None,
    ) -> CommittedVersion:
        """Publish a writable attachment's writes.

        See :meth:`HotLoadClient.commit`; cancel the awaiting task instead of
        passing ``cancel``.
        """
        poll = _poll_interval(poll_interval_sec)
        key = _commit_key(idempotency_key)
        deadline = _deadline(self._options, timeout_sec)
        try:
            body = await self._request(
                "POST",
                _commit_path(attachment_id),
                json=_commit_request(tags, update_head, expect),
                headers={_IDEMPOTENCY_HEADER: key},
                idempotent=True,
                deadline=deadline,
            )
        except (HotLoadTimeoutError, HotLoadConnectionError) as error:
            raise _commit_cut_off(attachment_id, key, error) from error
        version = _commit_outcome(attachment_id, _parse(WriteStatus, body), tags)
        if version is not None:
            return version
        return await self._await_commit(
            attachment_id, key, tags, deadline, poll_interval_sec=poll
        )

    async def list_attachments(self) -> list[VolumeAttachment]:
        """List this pod's attachments, including ``FAILED`` ones."""
        body = await self._request(
            "GET", _VOLUMES_PATH, timeout_sec=_LOOKUP_TIMEOUT_SEC
        )
        return _parse(_AttachmentList, body).volumes

    async def get_attachment(self, attachment_id: str) -> VolumeAttachment:
        """Return one attachment by id, whatever its state."""
        body = await self._request(
            "GET", _volume_path(attachment_id), timeout_sec=_LOOKUP_TIMEOUT_SEC
        )
        return _parse(VolumeAttachment, body)

    async def detach(self, attachment_id: str) -> None:
        """Remove the attachment's bind. See :meth:`HotLoadClient.detach`."""
        await self._request("DELETE", _volume_path(attachment_id))

    async def healthy(self) -> bool:
        """Whether the daemon answers right now. See :meth:`HotLoadClient.healthy`."""
        try:
            await self._request(
                "GET", _HEALTH_PATH, timeout_sec=_LOOKUP_TIMEOUT_SEC, max_retries=0
            )
        except HotLoadError:
            return False
        return True

    async def close(self) -> None:
        """Close the HTTP client if this object owns it. Attachments are unaffected."""
        if self.close_http_client_on_close:
            await self._http_client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def _await_commit(
        self,
        attachment_id: str,
        key: str,
        tags: Sequence[str],
        deadline: float,
        *,
        poll_interval_sec: float,
    ) -> CommittedVersion:
        while True:
            write: WriteStatus | None = None
            failure: HotLoadError | None = None
            now = time.monotonic()
            final = now >= deadline
            poll_deadline = (
                now + _final_commit_poll_grace(self._options) if final else deadline
            )
            try:
                body = await self._request(
                    "GET",
                    _volume_path(attachment_id),
                    timeout_sec=_LOOKUP_TIMEOUT_SEC,
                    max_retries=0 if final else None,
                    deadline=poll_deadline,
                )
                write = _polled_write(_parse(VolumeAttachment, body), key)
            except HotLoadError as error:
                failure = _poll_failure(error)
            version = _commit_outcome(attachment_id, write, tags)
            if version is not None:
                return version
            _check_commit_deadline(attachment_id, key, deadline, failure)
            sleep_sec = min(poll_interval_sec, max(deadline - time.monotonic(), 0.0))
            await asyncio.sleep(sleep_sec)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        idempotent: bool = False,
        deadline: float | None = None,
    ) -> bytes:
        attempts = _attempts(self._options, max_retries)
        attempt = 0
        in_flight: HotLoadAPIError | None = None
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise HotLoadTimeoutError(
                    f"Hot Load {method} through {self._options.socket_path} ran out of time."
                )
            attempt += 1
            pause = self._options.retry_interval_sec
            timeout = _attempt_timeout(self._options, timeout_sec, deadline)
            try:
                response = await _async_send_bounded(
                    self._http_client,
                    method,
                    path,
                    json=json,
                    headers=headers,
                    timeout=timeout,
                    deadline=deadline,
                )
                return _classify_response(response)
            except httpx.HTTPError as error:
                if (
                    attempt == attempts
                    or not _retry_http_error(error, method, idempotent)
                    or _out_of_time(deadline, pause)
                ):
                    raise _request_failure(
                        error, method, self._options.socket_path, idempotent, in_flight
                    ) from error
            except HotLoadAPIError as error:
                waiting = _waits_out(error, deadline)
                pause = _retry_pause(
                    self._options, error, timeout_sec, deadline, waiting
                )
                if not error.retryable or _out_of_time(deadline, pause):
                    raise
                if waiting:
                    attempt -= 1
                    in_flight = error
                elif attempt == attempts:
                    raise
            await asyncio.sleep(pause)


class _AttachmentList(BaseModel):
    volumes: list[VolumeAttachment]


def _poll_interval(poll_interval_sec: float | None) -> float:
    if poll_interval_sec is None:
        return _COMMIT_POLL_INTERVAL_SEC
    if not math.isfinite(poll_interval_sec) or poll_interval_sec <= 0:
        raise ValueError("poll_interval_sec must be positive")
    return poll_interval_sec


def _is_cancelled(cancel: _Cancel | None) -> bool:
    if cancel is None:
        return False
    return cancel.is_set() if isinstance(cancel, threading.Event) else bool(cancel())


_CANCEL_POLL_SLICE_SEC = 0.1


def _sleep_or_cancel(seconds: float, cancel: _Cancel | None) -> bool:
    if _is_cancelled(cancel):
        return True
    if seconds <= 0:
        return False
    if cancel is None:
        time.sleep(seconds)
        return False
    if isinstance(cancel, threading.Event):
        return cancel.wait(seconds)
    remaining = seconds
    end = time.monotonic() + seconds
    while remaining > 0:
        step = min(remaining, _CANCEL_POLL_SLICE_SEC)
        time.sleep(step)
        if _is_cancelled(cancel):
            return True
        remaining = min(remaining - step, end - time.monotonic())
    return False


def _commit_cancelled(attachment_id: str, key: str) -> HotLoadCommitTimeoutError:
    return HotLoadCommitTimeoutError(
        f"Hot Load commit of {attachment_id} was cancelled." + _COMMIT_INTERRUPTED_HINT,
        attachment_id,
        key,
    )


def _rebuilt_response(response: httpx.Response, content: bytes) -> httpx.Response:
    headers = response.headers.copy()
    headers.pop("content-encoding", None)
    headers.pop("content-length", None)
    return httpx.Response(
        response.status_code,
        headers=headers,
        content=content,
        request=response.request,
    )


def _final_commit_poll_grace(options: HotLoadClientOptions) -> float:
    return min(_FINAL_COMMIT_POLL_GRACE_SEC, options.request_timeout_sec)


@contextlib.contextmanager
def _bound_network_read(
    response: httpx.Response,
    deadline: float | None,
    cancel: _Cancel | None,
    method: str,
    path: str,
) -> Iterator[None]:
    stream = response.extensions.get("network_stream")
    orig_read = getattr(stream, "read", None)
    if stream is None or not callable(orig_read) or not hasattr(stream, "__dict__"):
        yield
        return

    def bounded_read(max_bytes: int, timeout: float | None = None) -> bytes:
        read_end = None if timeout is None else time.monotonic() + timeout
        if deadline is not None and read_end is not None:
            end: float | None = min(deadline, read_end)
        else:
            end = deadline if deadline is not None else read_end
        while True:
            if _is_cancelled(cancel):
                raise HotLoadTimeoutError(f"Hot Load {method} {path} was cancelled.")
            step: float | None = None
            if end is not None:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise httpx.ReadTimeout(
                        f"response body exceeded deadline on {method} {path}"
                    )
                step = remaining
            if cancel is not None:
                step = (
                    _CANCEL_POLL_SLICE_SEC
                    if step is None
                    else min(step, _CANCEL_POLL_SLICE_SEC)
                )
            try:
                return orig_read(max_bytes, timeout=step)
            except Exception as err:
                if type(err).__name__ == "ReadTimeout" and cancel is not None:
                    if _is_cancelled(cancel):
                        raise HotLoadTimeoutError(
                            f"Hot Load {method} {path} was cancelled."
                        ) from None
                    if end is None or time.monotonic() < end:
                        continue
                raise

    had_read = "read" in stream.__dict__
    saved = stream.__dict__.get("read")
    stream.__dict__["read"] = bounded_read
    try:
        yield
    finally:
        if had_read:
            stream.__dict__["read"] = saved
        else:
            stream.__dict__.pop("read", None)


def _send_bounded(
    http_client: httpx.Client,
    method: str,
    path: str,
    *,
    json: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None,
    timeout: httpx.Timeout,
    deadline: float | None,
    cancel: _Cancel | None = None,
) -> httpx.Response:
    if deadline is None and cancel is None:
        return http_client.request(
            method, path, json=json, headers=headers, timeout=timeout
        )
    with http_client.stream(
        method, path, json=json, headers=headers, timeout=timeout
    ) as response:
        if _is_cancelled(cancel):
            raise HotLoadTimeoutError(f"Hot Load {method} {path} was cancelled.")
        if deadline is not None:
            timeout_ext = response.request.extensions.get("timeout")
            if isinstance(timeout_ext, dict):
                timeout_ext["read"] = _remaining(deadline)
        chunks: list[bytes] = []
        with _bound_network_read(response, deadline, cancel, method, path):
            for chunk in response.iter_bytes():
                if _is_cancelled(cancel):
                    raise HotLoadTimeoutError(
                        f"Hot Load {method} {path} was cancelled."
                    )
                if deadline is not None and time.monotonic() > deadline:
                    raise httpx.ReadTimeout(
                        f"response body exceeded deadline on {method} {path}"
                    )
                chunks.append(chunk)
        content = b"".join(chunks)
    return _rebuilt_response(response, content)


async def _async_send_bounded(
    http_client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    json: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None,
    timeout: httpx.Timeout,
    deadline: float | None,
) -> httpx.Response:
    if deadline is None:
        return await http_client.request(
            method, path, json=json, headers=headers, timeout=timeout
        )
    async with http_client.stream(
        method, path, json=json, headers=headers, timeout=timeout
    ) as response:
        timeout_ext = response.request.extensions.get("timeout")
        if isinstance(timeout_ext, dict):
            timeout_ext["read"] = _remaining(deadline)
        chunks: list[bytes] = []
        try:
            async with asyncio.timeout(max(deadline - time.monotonic(), 0.0)):
                async for chunk in response.aiter_bytes():
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout(
                            f"response body exceeded deadline on {method} {path}"
                        )
                    chunks.append(chunk)
        except TimeoutError as error:
            raise httpx.ReadTimeout(
                f"response body exceeded deadline on {method} {path}"
            ) from error
        content = b"".join(chunks)
    return _rebuilt_response(response, content)


def _unix_socket_client(socket_path: Path, *, timeout_sec: float) -> httpx.Client:
    return httpx.Client(
        transport=httpx.HTTPTransport(uds=str(socket_path)),
        base_url=SOCKET_BASE_URL,
        timeout=_request_timeout(timeout_sec),
        headers=_default_headers(),
    )


def _unix_socket_async_client(
    socket_path: Path, *, timeout_sec: float
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=str(socket_path)),
        base_url=SOCKET_BASE_URL,
        timeout=_request_timeout(timeout_sec),
        headers=_default_headers(),
    )


def _request_timeout(read_timeout_sec: float) -> httpx.Timeout:
    return httpx.Timeout(
        read_timeout_sec, connect=min(_CONNECT_TIMEOUT_SEC, read_timeout_sec)
    )


def _default_headers() -> dict[str, str]:
    return {"Accept": "application/json", "User-Agent": user_agent()}


def _attempts(options: HotLoadClientOptions, max_retries: int | None) -> int:
    return (options.max_retries if max_retries is None else max_retries) + 1


def _attempt_timeout(
    options: HotLoadClientOptions, timeout_sec: float | None, deadline: float | None
) -> httpx.Timeout:
    if deadline is None:
        read_timeout_sec = (
            options.request_timeout_sec if timeout_sec is None else timeout_sec
        )
    elif timeout_sec is None:
        read_timeout_sec = _remaining(deadline)
    else:
        read_timeout_sec = min(timeout_sec, _remaining(deadline))
    return _request_timeout(read_timeout_sec)


def _remaining(deadline: float) -> float:
    # httpx needs a positive bound; callers check the deadline themselves.
    return max(deadline - time.monotonic(), 0.001)


def _out_of_time(deadline: float | None, pause: float) -> bool:
    return deadline is not None and time.monotonic() + pause >= deadline


def _attach_request(
    source: str,
    target: str,
    include: Sequence[str],
    exclude: Sequence[str],
    *,
    update_policy: Literal["pinned", "watch"] | None,
    mode: Literal["read", "writable"],
    tag: str | None,
    if_missing: Literal["empty"] | None,
    claim_key: str | None,
    on_abort: Literal["recover", "discard"] | None,
    recovery_ttl_sec: int | None,
    durability: Literal["fsync", "commit"] | None,
    write_buffer_bytes: int | None,
    privileged_xattrs: bool,
) -> dict[str, Any]:
    if update_policy not in (None, "pinned", "watch"):
        raise ValueError(
            f"update_policy must be 'pinned' or 'watch', not {update_policy!r}"
        )
    if update_policy == "watch" and mode == "writable":
        raise ValueError("update_policy='watch' requires mode='read'")
    body: dict[str, Any] = {"source": source, "target": target}
    if update_policy is not None:
        body["update_policy"] = update_policy
    # 64-bit fields cross the wire as decimal strings.
    write_fields: dict[str, Any] = {
        "tag": tag,
        "if_missing": if_missing,
        "claim_key": claim_key,
        "on_abort": on_abort,
        "recovery_ttl_sec": None if recovery_ttl_sec is None else str(recovery_ttl_sec),
        "durability": durability,
        "write_buffer_bytes": (
            None if write_buffer_bytes is None else str(write_buffer_bytes)
        ),
        "privileged_xattrs": privileged_xattrs or None,
    }
    write_fields = {
        name: value for name, value in write_fields.items() if value is not None
    }
    if mode == "read":
        if write_fields:
            raise ValueError(f"{', '.join(write_fields)} apply only to mode='writable'")
        if include:
            body["include"] = list(include)
        if exclude:
            body["exclude"] = list(exclude)
        return body
    if mode == "writable":
        if include or exclude:
            raise ValueError(
                "a writable attach takes no include or exclude;"
                " its commit publishes the whole tree"
            )
        return {"mode": mode, **body, **write_fields}
    raise ValueError(f"mode must be 'read' or 'writable', not {mode!r}")


def _commit_request(
    tags: Sequence[str], update_head: bool, expect: Mapping[str, str | None] | None
) -> dict[str, Any]:
    if isinstance(tags, str):
        raise TypeError("tags must be a sequence of tag names, not one string")
    body: dict[str, Any] = {"tags": list(tags), "update_head": update_head}
    if expect:
        body["expect"] = dict(expect)
    return body


def _volume_path(attachment_id: str) -> str:
    if not _ATTACHMENT_ID.fullmatch(attachment_id):
        raise ValueError(
            "attachment_id must be one path segment of letters, digits, '_' or '-'"
        )
    return f"{_VOLUMES_PATH}/{attachment_id}"


def _commit_path(attachment_id: str) -> str:
    return f"{_volume_path(attachment_id)}:commit"


def _deadline(options: HotLoadClientOptions, timeout_sec: float | None) -> float:
    if timeout_sec is not None and (not math.isfinite(timeout_sec) or timeout_sec <= 0):
        raise ValueError("timeout_sec must be positive")
    bound = options.request_timeout_sec if timeout_sec is None else timeout_sec
    return time.monotonic() + bound


def _polled_write(attachment: VolumeAttachment, key: str) -> WriteStatus | None:
    """The mount's write status from one read during a commit wait.

    The daemon leaves ``write`` out while the mount does not answer. Once it
    also reports the attachment ``FAILED`` the mount is gone, and waiting out
    the timeout would tell the caller nothing more.
    """
    if attachment.write is None and attachment.state is AttachmentState.FAILED:
        raise HotLoadCommitError(
            attachment.id,
            None,
            reason=(
                "the attachment is FAILED and its mount does not answer. If the"
                " daemon brings the attachment back, call commit again with the"
                " same arguments and this error's idempotency_key"
            ),
            idempotency_key=key,
        )
    return attachment.write


def _commit_outcome(
    attachment_id: str, write: WriteStatus | None, tags: Sequence[str]
) -> CommittedVersion | None:
    """The version a settled commit published, or ``None`` while it runs.

    A missing ``write`` block means the mount did not answer this read, so
    the wait goes on.
    """
    if write is None or write.state is WriteState.COMMITTING:
        return None
    if write.state is WriteState.COMMITTED:
        if write.committed is None:
            raise HotLoadProtocolError(
                f"Hot Load attachment {attachment_id} reports committed without a version"
            )
        # The status describes the mount's latest commit and names no key. A
        # version without a tag this call asked for is a later commit's.
        if not set(tags) <= set(write.committed.tags):
            raise HotLoadCommitError(
                attachment_id,
                write,
                reason=(
                    "the mount reports a later commit, "
                    f"{write.committed.digest} with tags {list(write.committed.tags)},"
                    " so this commit's own version is not available"
                ),
            )
        return write.committed
    raise HotLoadCommitError(attachment_id, write)


def _poll_failure(error: HotLoadError) -> HotLoadError:
    """Return a failed status read the commit wait polls through, or raise it.

    The commit runs on the node whatever this pod's reads do, so a read that
    failed for a reason that passes (the mount restarting, the daemon slow to
    answer) is no answer about the commit.
    """
    if isinstance(error, (HotLoadConnectionError, HotLoadTimeoutError)):
        return error
    if isinstance(error, HotLoadAPIError) and error.retryable:
        return error
    raise error


def _check_commit_deadline(
    attachment_id: str, key: str, deadline: float, failure: HotLoadError | None
) -> None:
    if time.monotonic() >= deadline:
        raise HotLoadCommitTimeoutError(
            f"Hot Load commit of {attachment_id} did not finish in time."
            + _COMMIT_INTERRUPTED_HINT,
            attachment_id,
            key,
        ) from failure


def _commit_cut_off(
    attachment_id: str, key: str, error: HotLoadError
) -> HotLoadCommitTimeoutError:
    return HotLoadCommitTimeoutError(
        f"Hot Load commit of {attachment_id} was cut off: {error}"
        + _COMMIT_INTERRUPTED_HINT,
        attachment_id,
        key,
    )


def _commit_key(idempotency_key: str | None) -> str:
    if idempotency_key is None:
        return uuid.uuid4().hex
    if not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
        raise ValueError("idempotency_key must be 1 to 256 printable ASCII characters")
    return idempotency_key


def _never_sent(error: httpx.HTTPError) -> bool:
    return isinstance(
        error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
    )


def _retry_http_error(error: httpx.HTTPError, method: str, idempotent: bool) -> bool:
    # A request the daemon never saw can be repeated by any method. Once it may
    # have been sent, only GET and a commit are safe: the daemon answers a
    # repeated commit key as it answered the first. Repeating an attach would
    # replay the key onto a record the daemon may have abandoned, and a
    # repeated detach would report NOT_FOUND for a delete that went through.
    if not isinstance(error, httpx.TransportError):
        return False
    return _never_sent(error) or method == "GET" or idempotent


def _retry_pause(
    options: HotLoadClientOptions,
    error: HotLoadAPIError,
    timeout_sec: float | None,
    deadline: float | None,
    waiting: bool,
) -> float:
    # The daemon's wait, capped so a long or mistaken hint cannot stall a
    # call for longer than one of its own attempts may take; when a call has
    # an overall deadline, _out_of_time enforces that bound instead.
    wait = max(options.retry_interval_sec, error.retry_after_sec or 0.0)
    if waiting:
        wait = max(wait, _IN_FLIGHT_POLL_INTERVAL_SEC)
    if timeout_sec is not None:
        return min(wait, timeout_sec)
    if deadline is not None:
        return wait
    return min(wait, options.request_timeout_sec)


def _waits_out(error: HotLoadAPIError, deadline: float | None) -> bool:
    # A move still coming up is waited out to the call's deadline and does not
    # spend a retry. Without a deadline nothing would end that wait.
    return deadline is not None and error.retryable and error.code == _IN_FLIGHT_CODE


def _request_failure(
    error: httpx.HTTPError,
    method: str,
    socket_path: Path,
    idempotent: bool,
    in_flight: HotLoadAPIError | None,
) -> HotLoadError:
    failure = _http_failure(error, method, socket_path, idempotent)
    # An attempt that ran out of time while waiting out a move says less than
    # the daemon's last answer did: the move was still coming up.
    if in_flight is not None and isinstance(failure, HotLoadTimeoutError):
        return in_flight
    return failure


def _http_failure(
    error: httpx.HTTPError, method: str, socket_path: Path, idempotent: bool
) -> HotLoadError:
    if not isinstance(error, httpx.TransportError):
        return HotLoadProtocolError(
            f"Hot Load {method} through {socket_path} returned an unusable response: {error}"
        )
    if _never_sent(error):
        return HotLoadConnectionError(
            f"could not connect to Hot Load through {socket_path}: {error}"
        )
    # A commit's caller wraps this error with its own hint.
    hint = "" if method == "GET" or idempotent else _INTERRUPTED_HINT
    if isinstance(error, httpx.TimeoutException):
        return HotLoadTimeoutError(
            f"Hot Load {method} through {socket_path} timed out.{hint}"
        )
    return HotLoadConnectionError(
        f"Hot Load {method} through {socket_path} was interrupted: {error}.{hint}"
    )


def _classify_response(response: httpx.Response) -> bytes:
    """Return the 2xx body, or raise the daemon's error."""
    if 200 <= response.status_code < 300:
        return response.content
    try:
        parsed = ErrorBody.model_validate_json(response.content)
    except ValidationError as error:
        raise HotLoadProtocolError(
            f"Hot Load returned HTTP {response.status_code} without a valid error body"
        ) from error
    retry_after_sec = parsed.retry_after_sec
    if retry_after_sec is None:
        retry_after_sec = _retry_after_header(response)
    raise HotLoadAPIError(
        response.status_code,
        parsed.code,
        parsed.message,
        parsed.retryable,
        retry_after_sec,
    )


def _retry_after_header(response: httpx.Response) -> float | None:
    # Only the delay-seconds form; the daemon never sends an HTTP date.
    value = response.headers.get(_RETRY_AFTER_HEADER)
    if value is None or not _DELAY_SECONDS.fullmatch(value.strip()):
        return None
    return float(value)


def _parse(model: type[_ModelT], body: bytes) -> _ModelT:
    try:
        return model.model_validate_json(body)
    except ValidationError as error:
        raise HotLoadProtocolError(
            f"Hot Load returned an invalid {model.__name__}: {error}"
        ) from error


def _ready_attachment(
    attachment: VolumeAttachment,
    update_policy: Literal["pinned", "watch"] | None,
    *,
    stacklevel: int = 3,
) -> VolumeAttachment:
    if attachment.state is not AttachmentState.READY:
        raise HotLoadAttachError(attachment)
    if update_policy == "watch" and attachment.update_policy != "watch":
        reported = (
            "did not report its update policy"
            if attachment.update_policy is None
            else f"reported update_policy={attachment.update_policy!r}"
        )
        warnings.warn(
            f"Hot Load attachment {attachment.id} at {attachment.path} is ready, "
            f"but watching was not confirmed: the daemon {reported}. "
            "The attachment remains available.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return attachment
