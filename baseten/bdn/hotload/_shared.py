"""Shared cache volume helper on top of :class:`HotLoadClient`.

Multiple replicas can attach one shared volume at startup, read existing
content, and publish new files once ready. :class:`SharedVolume` handles
read-only fallback on write refusal or ``CLAIM_HELD``, ``TARGET_IN_USE`` reuse
without detaching foreign or differently-moded mounts, single-retry
``REF_MOVED`` recovery on commit, bounded timeout adoption, and best-effort
detach with ``COMMIT_IN_FLIGHT`` retry.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self

from baseten.bdn.hotload._client import HotLoadClient, _deadline, _out_of_time
from baseten.bdn.hotload._models import (
    AttachmentMode,
    AttachmentState,
    CommittedVersion,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadCommitError,
    HotLoadError,
    HotLoadTimeoutError,
    VolumeAttachment,
)
from baseten.bdn.volumes._errors import VolumeRefError
from baseten.bdn.volumes._ref import VolumeRef

logger = logging.getLogger(__name__)

_WRITE_REFUSAL_CODES = frozenset({"PERMISSION_DENIED", "FORBIDDEN", "CLAIM_HELD"})
_COMMIT_IN_FLIGHT_POLL_SEC = 1.0
_MIN_DETACH_RETRY_SEC = 0.1
_DEFAULT_CLOSE_TIMEOUT_SEC = 10.0
_ADOPT_LOOKUP_TIMEOUT_SEC = 2.0
_CLEANUP_TIMEOUT_SEC = 2.0


class SharedVolume:
    """One shared volume attached through :class:`HotLoadClient`.

    Open through :meth:`open`. Usable as a context manager; exiting calls
    :meth:`close`, which performs a best-effort detach of an owned attachment.
    """

    def __init__(
        self,
        client: HotLoadClient,
        source: str,
        target: str,
        att: VolumeAttachment,
        writable: bool,
        fallback_reason: str | None,
        fail_open: bool,
        owns: bool,
        write_kwargs: dict[str, Any],
    ) -> None:
        self._client = client
        self._source, self._target = source, target
        self._attachment, self._writable = att, writable
        self._fallback_reason, self._fail_open = fallback_reason, fail_open
        self._owns_attachment, self._write_kwargs = owns, write_kwargs
        self._detached = self._closed = False
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """Container path where the shared volume is mounted."""
        return Path(self._attachment.path)

    @property
    def writable(self) -> bool:
        """Whether this handle can commit writes to the shared volume."""
        return self._writable

    @property
    def fallback_reason(self) -> str | None:
        """Why a requested writable open fell back to read-only, if it did."""
        return self._fallback_reason

    @property
    def attachment(self) -> VolumeAttachment:
        """The current underlying Hot Load attachment."""
        return self._attachment

    @classmethod
    def open(
        cls,
        client: HotLoadClient,
        source: str,
        *,
        target: str,
        tag: str | None = None,
        writable: bool = True,
        timeout_sec: float | None = None,
        fail_open: bool = True,
        if_missing: Literal["empty"] | None = "empty",
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
    ) -> SharedVolume | None:
        """Attach *source* at *target* for shared read/write use.

        Falls back to read-only (setting :attr:`fallback_reason`) on HTTP 403,
        ``PERMISSION_DENIED``, ``FORBIDDEN``, or ``CLAIM_HELD``. On
        ``TARGET_IN_USE``, reuses or re-pins this pod's own ``READY`` attachment
        of *source* without taking ownership or detaching other mounts. On
        attach timeout, performs a short bounded lookup to adopt a matching
        ``READY`` attachment. When *fail_open* is ``True`` (default), Hot Load
        errors log a warning and return ``None`` instead of raising.
        """
        deadline = _deadline(client.options, timeout_sec)
        write_kwargs: dict[str, Any] = {
            "tag": tag,
            "if_missing": if_missing,
            "claim_key": claim_key,
            "on_abort": on_abort,
            "recovery_ttl_sec": recovery_ttl_sec,
            "durability": durability,
            "write_buffer_bytes": write_buffer_bytes,
        }
        try:
            att, is_rw, reason, owns = _open_attachment(
                client, source, target, writable, write_kwargs, deadline
            )
        except HotLoadError as err:
            if not fail_open:
                raise
            prior = (
                f"; prior: {err.__cause__}"
                if isinstance(err.__cause__, HotLoadError)
                else ""
            )
            logger.warning(
                "shared volume %s (%r) unavailable (%s%s)", source, target, err, prior
            )
            return None
        return cls(
            client, source, target, att, is_rw, reason, fail_open, owns, write_kwargs
        )

    def commit(
        self,
        apply_changes: Callable[[Path], bool],
        *,
        tags: Sequence[str] | None = None,
        update_head: bool = False,
        expect: Mapping[str, str | None] | None = None,
        timeout_sec: float | None = None,
        fail_open: bool | None = None,
    ) -> CommittedVersion | None:
        """Apply changes to the mount and publish them as a new version.

        Calls ``apply_changes(self.path)`` and commits only when it returns
        ``True``. On ``REF_MOVED`` without *expect*, detaches the stale mount,
        attaches a fresh writable mount of the source, re-runs *apply_changes*
        on the fresh path, and commits once more before giving up. Returns
        ``None`` when read-only, when *apply_changes* returns ``False``, or
        when *fail_open* handles a Hot Load error.
        """
        if isinstance(tags, str):
            raise TypeError("tags must be a sequence of tag names, not one string")
        deadline = _deadline(self._client.options, timeout_sec)
        tag = self._write_kwargs["tag"]
        commit_tags = (() if tag is None else (tag,)) if tags is None else tuple(tags)
        open_fail = self._fail_open if fail_open is None else fail_open
        try:
            with self._lock:
                if self._closed or self._detached:
                    raise HotLoadError(f"shared volume {self._target!r} is closed")
                if not self._writable:
                    logger.info("skipping commit on read-only %s", self._target)
                    return None
                att_id, mount_path = self._attachment.id, Path(self._attachment.path)
            if not apply_changes(mount_path):
                return None
            try:
                return self._client._commit(
                    att_id,
                    tags=commit_tags,
                    update_head=update_head,
                    expect=expect,
                    deadline=deadline,
                )
            except HotLoadCommitError as err:
                if not _is_ref_moved(err) or expect:
                    raise
                return self._retry_after_ref_moved(
                    att_id, apply_changes, commit_tags, update_head, deadline
                )
        except HotLoadError as err:
            if not open_fail:
                raise
            logger.warning(
                "commit of %s (%r) failed: %s", self._source, self._target, err
            )
            return None

    def close(self, *, timeout_sec: float | None = None) -> None:
        """Best-effort detach of an owned attachment within *timeout_sec*.

        Defaults to a short bounded timeout, retries on ``COMMIT_IN_FLIGHT``,
        never raises :class:`HotLoadError`, and can be retried after failure.
        """
        bound = (
            min(self._client.options.request_timeout_sec, _DEFAULT_CLOSE_TIMEOUT_SEC)
            if timeout_sec is None
            else timeout_sec
        )
        deadline = _deadline(self._client.options, bound)
        with self._lock:
            self._closed = True
            if self._detached or not self._owns_attachment:
                return
            att_id = self._attachment.id
        if _best_effort_detach(self._client, att_id, self._target, deadline):
            with self._lock:
                if self._attachment.id == att_id:
                    self._detached = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _retry_after_ref_moved(
        self,
        old_id: str,
        apply_changes: Callable[[Path], bool],
        commit_tags: tuple[str, ...],
        update_head: bool,
        deadline: float,
    ) -> CommittedVersion | None:
        closed_err = HotLoadError(f"shared volume {self._target!r} is closed")
        with self._lock:
            if self._closed:
                raise closed_err
        _detach_with_retry(self._client, old_id, deadline)
        with self._lock:
            self._detached, self._writable = True, False
            if self._closed:
                raise closed_err
        try:
            fresh = _attach_or_adopt(
                self._client,
                self._source,
                self._target,
                AttachmentMode.WRITABLE,
                deadline,
                self._write_kwargs,
            )
        except HotLoadError:
            with self._lock:
                self._closed = True
            raise
        with self._lock:
            raced = self._closed
            if not raced:
                self._attachment, self._detached = fresh, False
                self._writable = self._owns_attachment = True
        if raced:
            _best_effort_detach(
                self._client,
                fresh.id,
                self._target,
                time.monotonic() + _CLEANUP_TIMEOUT_SEC,
            )
            raise closed_err
        if not apply_changes(Path(fresh.path)):
            return None
        return self._client._commit(
            fresh.id, tags=commit_tags, update_head=update_head, deadline=deadline
        )


def _open_attachment(
    client: HotLoadClient,
    source: str,
    target: str,
    writable: bool,
    write_kwargs: dict[str, Any],
    deadline: float,
) -> tuple[VolumeAttachment, bool, str | None, bool]:
    mode = AttachmentMode.WRITABLE if writable else AttachmentMode.READ
    reason: str | None = None
    prior_err: HotLoadError | None = None
    while True:
        try:
            extra = write_kwargs if mode is AttachmentMode.WRITABLE else {}
            att = _attach_or_adopt(client, source, target, mode, deadline, extra)
            return att, mode is AttachmentMode.WRITABLE, reason, True
        except HotLoadError as err:
            if isinstance(err, HotLoadAPIError):
                if mode is AttachmentMode.WRITABLE and (
                    err.status_code == 403 or err.code in _WRITE_REFUSAL_CODES
                ):
                    reason = f"writable attach refused ({err.code}): {err.message}"
                    prior_err = err
                    logger.warning(
                        "writable attach of %s (%r) refused; falling back to read-only: %s",
                        source,
                        target,
                        reason,
                    )
                    mode = AttachmentMode.READ
                    continue
                if err.code == "TARGET_IN_USE":
                    existing = _matching_ready(
                        client._list_attachments(deadline=deadline), target, source
                    )
                    if existing is not None:
                        if existing.mode is AttachmentMode.WRITABLE:
                            return (
                                existing,
                                mode is AttachmentMode.WRITABLE,
                                reason,
                                False,
                            )
                        if not (existing.include or existing.exclude):
                            if mode is AttachmentMode.READ:
                                return existing, False, reason, False
                            reason = f"target {target!r} is held by a read-only attachment of {source}"
                            logger.warning(
                                "target %r holds read-only %s; re-pinning",
                                target,
                                source,
                            )
                            policy = {"update_policy": existing.update_policy}
                            repinned = _attach_or_adopt(
                                client,
                                source,
                                target,
                                AttachmentMode.READ,
                                deadline,
                                policy,
                            )
                            return repinned, False, reason, False
            if prior_err is not None:
                raise err from prior_err
            raise


def _attach_or_adopt(
    client: HotLoadClient,
    source: str,
    target: str,
    mode: AttachmentMode,
    deadline: float,
    extra: dict[str, Any],
) -> VolumeAttachment:
    # Check before sending so a skipped attach never adopts a pre-existing mount.
    if time.monotonic() >= deadline:
        raise HotLoadTimeoutError(f"attach of {source} ({target!r}) ran out of time")
    try:
        return client._attach(
            source, target=target, mode=mode.value, deadline=deadline, **extra
        )
    except HotLoadAttachError as err:
        _best_effort_detach(
            client, err.attachment.id, target, time.monotonic() + _CLEANUP_TIMEOUT_SEC
        )
        raise
    except HotLoadTimeoutError:
        try:
            atts = client._list_attachments(
                deadline=time.monotonic() + _ADOPT_LOOKUP_TIMEOUT_SEC, max_retries=0
            )
        except HotLoadError:
            atts = ()
        if (adopted := _matching_ready(atts, target, source, mode=mode)) is not None:
            return adopted
        raise


def _matching_ready(
    attachments: Sequence[VolumeAttachment],
    target: str,
    source: str,
    *,
    mode: AttachmentMode | None = None,
) -> VolumeAttachment | None:
    att = next((a for a in attachments if a.target == target), None)
    if (
        att is None
        or att.state is not AttachmentState.READY
        or not _same_source(att.source, source)
    ):
        return None
    if mode is not None and (
        att.mode is not mode
        or (mode is AttachmentMode.READ and bool(att.include or att.exclude))
    ):
        return None
    return att


def _detach_with_retry(
    client: HotLoadClient, attachment_id: str, deadline: float
) -> None:
    while True:
        try:
            client._detach(attachment_id, deadline=deadline)
            return
        except HotLoadAPIError as err:
            if err.code == "NOT_FOUND" or err.status_code == 404:
                return
            if err.code != "COMMIT_IN_FLIGHT":
                raise
            wait = (
                _COMMIT_IN_FLIGHT_POLL_SEC
                if err.retry_after_sec is None
                else err.retry_after_sec
            )
            pause = max(client.options.retry_interval_sec, wait, _MIN_DETACH_RETRY_SEC)
            if _out_of_time(deadline, pause):
                raise
            time.sleep(pause)


def _best_effort_detach(
    client: HotLoadClient, attachment_id: str, target: str, deadline: float
) -> bool:
    try:
        _detach_with_retry(client, attachment_id, deadline)
        return True
    except HotLoadError as err:
        logger.warning("detach of %s (%r) failed: %s", attachment_id, target, err)
        return False


def _same_source(existing: str, requested: str) -> bool:
    try:
        return VolumeRef.parse(existing) == VolumeRef.parse(requested)
    except VolumeRefError:
        return existing.strip() == requested.strip()


def _is_ref_moved(err: HotLoadCommitError) -> bool:
    return err.code == "REF_MOVED" or (
        err.code is None
        and err.write is not None
        and err.write.error is not None
        and "REF_MOVED" in err.write.error.message
    )
