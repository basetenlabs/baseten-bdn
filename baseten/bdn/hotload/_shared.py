"""Shared cache volume helper on top of :class:`HotLoadClient`.

Multiple replicas can attach one shared volume at startup, read existing
content, and publish new files once ready. :class:`SharedVolume` handles
read-only fallback on write refusal or ``CLAIM_HELD``, ``TARGET_IN_USE`` reuse
without detaching foreign or differently-moded mounts, single-retry
``REF_MOVED`` recovery on commit, bounded timeout adoption, and best-effort
detach with ``COMMIT_IN_FLIGHT`` retry.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self, overload

from baseten.bdn.hotload._client import (
    _CANCEL_POLL_SLICE_SEC,
    Cancel,
    HotLoadClient,
    _deadline,
    _is_cancelled,
    _out_of_time,
    _poll_interval,
    _sleep_or_cancel,
)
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

logger = logging.getLogger(__name__)

_WRITE_REFUSAL_CODES = frozenset({"PERMISSION_DENIED", "FORBIDDEN", "CLAIM_HELD"})
_COMMIT_IN_FLIGHT_POLL_SEC = 1.0
_MIN_DETACH_RETRY_SEC = 0.1
_DEFAULT_CLOSE_TIMEOUT_SEC = 10.0
_ADOPT_LOOKUP_TIMEOUT_SEC = 2.0
_ADOPT_RESERVE_FRACTION = 0.2
_CLEANUP_TIMEOUT_SEC = 2.0


class SharedVolume:
    """One shared volume attached through :class:`HotLoadClient`.

    Open through :meth:`open`; use one instance per target at a time. Usable as
    a context manager; exiting calls :meth:`close`, which performs a best-effort
    detach of an owned attachment.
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
        on_error: Callable[[HotLoadError], None] | None = None,
    ) -> None:
        self._client = client
        self._source, self._target = source, target
        self._attachment, self._writable = att, writable
        self._fallback_reason, self._fail_open = fallback_reason, fail_open
        self._owns_attachment, self._write_kwargs = owns, write_kwargs
        self._on_error = on_error
        self._detached = self._closed = False
        self._lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._commit_owner: int | None = None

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
        """Why a writable open fell back to read-only, or ``None`` if it did not."""
        return self._fallback_reason

    @property
    def attachment(self) -> VolumeAttachment:
        """The current underlying Hot Load attachment."""
        return self._attachment

    @overload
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
        fail_open: Literal[False] = False,
        on_error: Callable[[HotLoadError], None] | None = None,
        if_missing: Literal["empty"] | None = "empty",
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
    ) -> SharedVolume: ...

    @overload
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
        fail_open: bool,
        on_error: Callable[[HotLoadError], None] | None = None,
        if_missing: Literal["empty"] | None = "empty",
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
    ) -> SharedVolume | None: ...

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
        fail_open: bool = False,
        on_error: Callable[[HotLoadError], None] | None = None,
        if_missing: Literal["empty"] | None = "empty",
        claim_key: str | None = None,
        on_abort: Literal["recover", "discard"] | None = None,
        recovery_ttl_sec: int | None = None,
        durability: Literal["fsync", "commit"] | None = None,
        write_buffer_bytes: int | None = None,
    ) -> SharedVolume | None:
        """Attach *source* at *target* for shared read/write use.

        Falls back to read-only (setting :attr:`fallback_reason`) on HTTP 403,
        ``PERMISSION_DENIED``, ``FORBIDDEN``, or ``CLAIM_HELD`` (without
        retrying ``CLAIM_HELD``), and adopts a matching ``READY`` attachment on
        attach timeout within *timeout_sec*. On ``TARGET_IN_USE``, never
        detaches another source or mode: a writable open reuses and takes
        ownership of this pod's matching ``READY`` writable mount, while a
        found unfiltered read-only mount (reused or re-pinned) and any mount
        reused by a read-only open or fallback are not owned (a read attach
        moved in place by the daemon is owned).

        Returns a :class:`SharedVolume`, or ``None`` when *fail_open* is
        ``True`` and a :class:`HotLoadError` occurs (logging a warning and
        calling *on_error* if given). Raises :class:`ValueError` on invalid
        arguments and :class:`HotLoadError` on attach failure when *fail_open*
        is ``False`` (default).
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
            if on_error is not None:
                on_error(err)
            return None
        return cls(
            client,
            source,
            target,
            att,
            is_rw,
            reason,
            fail_open,
            owns,
            write_kwargs,
            on_error=on_error,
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
        poll_interval_sec: float | None = None,
        cancel: threading.Event | Callable[[], bool] | None = None,
    ) -> CommittedVersion | None:
        """Apply changes to the mount and publish them as a new version.

        Calls ``apply_changes(self.path)`` and commits only when it returns
        ``True``; concurrent commits run one at a time. On ``REF_MOVED``
        without *expect*, detaches the stale mount, attaches a fresh writable
        mount of the source, re-runs *apply_changes* on the fresh path, and
        commits once more before giving up.

        Returns the :class:`CommittedVersion`, or ``None`` when read-only, when
        *apply_changes* returns ``False``, or when fail-open suppresses a
        :class:`HotLoadError` (logging a warning and calling *on_error* if
        set). *fail_open* inherits the :meth:`open` setting when ``None``.
        Raises :class:`TypeError` or :class:`ValueError` on invalid arguments,
        and :class:`HotLoadError` on failure when not failing open.
        """
        if isinstance(tags, str):
            raise TypeError("tags must be a sequence of tag names, not one string")
        if poll_interval_sec is not None:
            _poll_interval(poll_interval_sec)
        deadline = _deadline(self._client.options, timeout_sec)
        tag = self._write_kwargs["tag"]
        commit_tags = (() if tag is None else (tag,)) if tags is None else tuple(tags)
        open_fail = self._fail_open if fail_open is None else fail_open
        try:
            with _acquire_by(self._commit_lock, deadline, self._target, cancel=cancel):
                with self._lock:
                    if self._closed or self._detached:
                        raise HotLoadError(f"shared volume {self._target!r} is closed")
                    if not self._writable:
                        logger.info("skipping commit on read-only %s", self._target)
                        return None
                    self._commit_owner = threading.get_ident()
                    att_id, mount_path = (
                        self._attachment.id,
                        Path(self._attachment.path),
                    )
                try:
                    if _is_cancelled(cancel):
                        raise HotLoadTimeoutError(
                            f"commit of {self._target!r} was cancelled"
                        )
                    if not apply_changes(mount_path):
                        return None
                    with self._lock:
                        if self._closed:
                            raise HotLoadError(
                                f"shared volume {self._target!r} is closed"
                            )
                    try:
                        return self._client._commit(
                            att_id,
                            tags=commit_tags,
                            update_head=update_head,
                            expect=expect,
                            deadline=deadline,
                            poll_interval_sec=poll_interval_sec,
                            cancel=cancel,
                        )
                    except HotLoadCommitError as err:
                        if not _is_ref_moved(err) or expect:
                            raise
                        return self._retry_after_ref_moved(
                            att_id,
                            apply_changes,
                            commit_tags,
                            update_head,
                            deadline,
                            poll_interval_sec=poll_interval_sec,
                            cancel=cancel,
                        )
                finally:
                    self._cleanup_if_closed(deadline, poll_interval_sec)
        except HotLoadError as err:
            if not open_fail:
                raise
            logger.warning(
                "commit of %s (%r) failed: %s", self._source, self._target, err
            )
            if self._on_error is not None:
                self._on_error(err)
            return None

    def close(
        self,
        *,
        timeout_sec: float | None = None,
        poll_interval_sec: float | None = None,
        cancel: threading.Event | Callable[[], bool] | None = None,
    ) -> None:
        """Best-effort detach of an owned attachment within *timeout_sec*.

        Defaults to a short bounded timeout, retries on ``COMMIT_IN_FLIGHT``,
        respects *poll_interval_sec* and *cancel*, and can be retried if detach
        fails. Always fails open on :class:`HotLoadError` (logging a warning
        and calling *on_error* if set) and returns ``None``. Raises
        :class:`ValueError` on invalid timeout or poll interval.
        """
        if poll_interval_sec is not None:
            _poll_interval(poll_interval_sec)
        bound = (
            min(self._client.options.request_timeout_sec, _DEFAULT_CLOSE_TIMEOUT_SEC)
            if timeout_sec is None
            else timeout_sec
        )
        deadline = _deadline(self._client.options, bound)
        with self._lock:
            if (
                self._commit_owner == threading.get_ident()
                or not self._owns_attachment
                or (self._detached and self._commit_owner is None)
            ):
                self._closed = True
                return
        try:
            with (
                _acquire_by(
                    self._commit_lock, deadline, self._target, cancel=cancel, op="close"
                ),
                self._lock,
            ):
                self._closed = True
                if self._detached or not self._owns_attachment:
                    return
                att_id = self._attachment.id
        except HotLoadTimeoutError as err:
            with self._lock:
                self._closed = True
            logger.warning("detach of %r failed: %s", self._target, err)
            if self._on_error is not None:
                self._on_error(err)
            return
        if _best_effort_detach(
            self._client,
            att_id,
            self._target,
            deadline,
            poll_interval_sec=poll_interval_sec,
            cancel=cancel,
            on_error=self._on_error,
        ):
            with self._lock:
                if self._attachment.id == att_id:
                    self._detached = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _cleanup_if_closed(
        self, deadline: float, poll_interval_sec: float | None
    ) -> None:
        try:
            with self._lock:
                if not (self._closed and not self._detached and self._owns_attachment):
                    return
                detach_id = self._attachment.id
            if _best_effort_detach(
                self._client,
                detach_id,
                self._target,
                min(deadline, time.monotonic() + _CLEANUP_TIMEOUT_SEC),
                poll_interval_sec=poll_interval_sec,
                on_error=self._on_error,
            ):
                with self._lock:
                    if self._attachment.id == detach_id:
                        self._detached = True
        finally:
            with self._lock:
                self._commit_owner = None

    def _retry_after_ref_moved(
        self,
        old_id: str,
        apply_changes: Callable[[Path], bool],
        commit_tags: tuple[str, ...],
        update_head: bool,
        deadline: float,
        *,
        poll_interval_sec: float | None,
        cancel: Cancel | None,
    ) -> CommittedVersion | None:
        closed_err = HotLoadError(f"shared volume {self._target!r} is closed")
        with self._lock:
            if self._closed:
                raise closed_err
        _detach_with_retry(
            self._client,
            old_id,
            deadline,
            poll_interval_sec=poll_interval_sec,
            cancel=cancel,
        )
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
                cancel=cancel,
            )
        except HotLoadError:
            with self._lock:
                self._closed = True
            raise
        with self._lock:
            self._attachment, self._detached = fresh, False
            self._owns_attachment = True
            raced = self._closed
            if not raced:
                self._writable = True
        if raced:
            raise closed_err
        if _is_cancelled(cancel):
            raise HotLoadTimeoutError(f"commit of {self._target!r} was cancelled")
        if not apply_changes(Path(fresh.path)):
            return None
        with self._lock:
            if self._closed:
                raise closed_err
        return self._client._commit(
            fresh.id,
            tags=commit_tags,
            update_head=update_head,
            deadline=deadline,
            poll_interval_sec=poll_interval_sec,
            cancel=cancel,
        )


@contextlib.contextmanager
def _acquire_by(
    lock: threading.Lock,
    deadline: float,
    target: str,
    cancel: Cancel | None = None,
    op: str = "commit",
) -> Iterator[None]:
    while True:
        if _is_cancelled(cancel):
            raise HotLoadTimeoutError(f"{op} of {target!r} was cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if lock.acquire(blocking=False):
                break
            raise HotLoadTimeoutError(
                f"{op} of {target!r} timed out waiting for another commit"
            )
        step = remaining if cancel is None else min(remaining, _CANCEL_POLL_SLICE_SEC)
        if lock.acquire(timeout=step):
            break
    try:
        yield
    finally:
        lock.release()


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
            stop_on = (
                _WRITE_REFUSAL_CODES if mode is AttachmentMode.WRITABLE else frozenset()
            )
            att = _attach_or_adopt(
                client, source, target, mode, deadline, extra, stop_on_codes=stop_on
            )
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
                            is_rw = mode is AttachmentMode.WRITABLE
                            return existing, is_rw, reason, is_rw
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
                            # Never adopt or detach the pre-existing un-repinned mount if re-pin fails.
                            repinned = _attach_or_adopt(
                                client,
                                source,
                                target,
                                AttachmentMode.READ,
                                deadline,
                                policy,
                                allow_adopt=False,
                                cleanup_failed=False,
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
    *,
    allow_adopt: bool = True,
    cleanup_failed: bool = True,
    stop_on_codes: frozenset[str] = frozenset(),
    cancel: Cancel | None = None,
) -> VolumeAttachment:
    if _is_cancelled(cancel):
        raise HotLoadTimeoutError(f"attach of {source} ({target!r}) was cancelled")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise HotLoadTimeoutError(f"attach of {source} ({target!r}) ran out of time")
    # Reserve a slice of the caller's deadline for adoption so total time stays <= timeout_sec.
    attach_deadline = (
        deadline - min(_ADOPT_LOOKUP_TIMEOUT_SEC, remaining * _ADOPT_RESERVE_FRACTION)
        if allow_adopt
        else deadline
    )
    try:
        return client._attach(
            source,
            target=target,
            mode=mode.value,
            deadline=attach_deadline,
            stop_on_codes=stop_on_codes,
            cancel=cancel,
            **extra,
        )
    except HotLoadAttachError as err:
        if cleanup_failed:
            cleanup_deadline = min(deadline, time.monotonic() + _CLEANUP_TIMEOUT_SEC)
            if time.monotonic() < cleanup_deadline:
                _best_effort_detach(client, err.attachment.id, target, cleanup_deadline)
        raise
    except HotLoadTimeoutError:
        if not allow_adopt or _is_cancelled(cancel) or time.monotonic() >= deadline:
            raise
        try:
            atts = client._list_attachments(deadline=deadline, max_retries=0)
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
        or _canonical_source(att.source) != _canonical_source(source)
    ):
        return None
    if mode is not None and (
        att.mode is not mode
        or (mode is AttachmentMode.READ and bool(att.include or att.exclude))
    ):
        return None
    return att


def _detach_with_retry(
    client: HotLoadClient,
    attachment_id: str,
    deadline: float,
    *,
    poll_interval_sec: float | None = None,
    cancel: Cancel | None = None,
) -> None:
    while True:
        if _is_cancelled(cancel):
            raise HotLoadTimeoutError(f"detach of {attachment_id} was cancelled")
        try:
            client._detach(attachment_id, deadline=deadline, cancel=cancel)
            return
        except HotLoadAPIError as err:
            if err.code == "NOT_FOUND" or err.status_code == 404:
                return
            if err.code != "COMMIT_IN_FLIGHT":
                raise
            if err.retry_after_sec is not None:
                wait = max(err.retry_after_sec, _MIN_DETACH_RETRY_SEC)
            elif poll_interval_sec is not None:
                wait = poll_interval_sec
            else:
                wait = _COMMIT_IN_FLIGHT_POLL_SEC
            pause = max(client.options.retry_interval_sec, wait)
            if _out_of_time(deadline, pause):
                raise
            if _sleep_or_cancel(pause, cancel):
                raise HotLoadTimeoutError(f"detach of {attachment_id} was cancelled")


def _best_effort_detach(
    client: HotLoadClient,
    attachment_id: str,
    target: str,
    deadline: float,
    *,
    poll_interval_sec: float | None = None,
    cancel: Cancel | None = None,
    on_error: Callable[[HotLoadError], None] | None = None,
) -> bool:
    try:
        _detach_with_retry(
            client,
            attachment_id,
            deadline,
            poll_interval_sec=poll_interval_sec,
            cancel=cancel,
        )
        return True
    except HotLoadError as err:
        logger.warning("detach of %s (%r) failed: %s", attachment_id, target, err)
        if on_error is not None:
            on_error(err)
        return False


def _canonical_source(text: str) -> str:
    ref = text.strip()
    if not ref.startswith("bdn:"):
        return ref
    ns, sep, tail = ref[4:].partition("/")
    if not sep:
        return f"bdn:{ns.lower()}"
    vol_part, path_sep, path_tail = tail.partition("/")
    if (at := vol_part.find("@")) >= 0:
        vol_sel = f"{vol_part[:at].lower()}@{vol_part[at + 1 :].lower()}"
    elif (colon := vol_part.find(":")) >= 0:
        vol_sel = f"{vol_part[:colon].lower()}:{vol_part[colon + 1 :]}"
    else:
        vol_sel = vol_part.lower()
    return f"bdn:{ns.lower()}/{vol_sel}{path_sep}{path_tail}"


def _is_ref_moved(err: HotLoadCommitError) -> bool:
    return err.code == "REF_MOVED" or (
        err.code is None
        and err.write is not None
        and err.write.error is not None
        and "REF_MOVED" in err.write.error.message
    )
