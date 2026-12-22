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
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self, overload

from baseten.bdn.hotload._client import (
    _CANCEL_POLL_SLICE_SEC,
    HotLoadClient,
    _Cancel,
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
    HotLoadConnectionError,
    HotLoadError,
    HotLoadTimeoutError,
    VolumeAttachment,
)

logger = logging.getLogger(__name__)

_WRITE_REFUSAL_CODES = frozenset(
    {
        "PERMISSION_DENIED",
        "FORBIDDEN",
        "CLAIM_HELD",
        "AGENT_PREDATES_COMMIT_GUARD",
        "SOURCE_UNSUPPORTED",
    }
)
_DETACH_RETRY_CODES = frozenset(
    {"COMMIT_IN_FLIGHT", "DISCARD_INCOMPLETE", "UNAVAILABLE"}
)
_COMMIT_IN_FLIGHT_POLL_SEC = 1.0
_MIN_DETACH_RETRY_SEC = 0.1
_DEFAULT_CLOSE_TIMEOUT_SEC = 10.0
_ADOPT_LOOKUP_TIMEOUT_SEC = 2.0
_ADOPT_RESERVE_FRACTION = 0.2
_CLEANUP_TIMEOUT_SEC = 2.0
_OPEN_TOKEN = object()


class SharedVolume:
    """One shared volume attached through :class:`HotLoadClient`.

    Open through :meth:`open`; use one instance per target at a time. Usable as
    a context manager; exiting calls :meth:`close`, which performs a best-effort
    detach of an owned attachment.
    """

    def __init__(
        self,
        *,
        _token: object,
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
        if _token is not _OPEN_TOKEN:
            raise TypeError(
                "SharedVolume cannot be constructed directly; use SharedVolume.open()"
            )
        self._client = client
        self._source, self._target = source, target
        self._attachment, self._writable = att, writable
        self._fallback_reason, self._fail_open = fallback_reason, fail_open
        self._owns_attachment, self._write_kwargs = owns, write_kwargs
        self._on_error = on_error
        self._detached = self._closed = False
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._commit_owner: int | None = None
        self._close_deadline: float | None = None
        self._close_poll_interval: float | None = None
        self._close_cancel: _Cancel | None = None
        self._cleanup_attempted = False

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
        cancel: threading.Event | Callable[[], bool] | None = None,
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
        cancel: threading.Event | Callable[[], bool] | None = None,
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
        cancel: threading.Event | Callable[[], bool] | None = None,
    ) -> SharedVolume | None:
        """Attach *source* at *target* for shared read/write use.

        Falls back to read-only (setting :attr:`fallback_reason`) on HTTP 403,
        ``PERMISSION_DENIED``, ``FORBIDDEN``, ``CLAIM_HELD``,
        ``AGENT_PREDATES_COMMIT_GUARD``, or ``SOURCE_UNSUPPORTED`` (without
        retrying those codes), and adopts a matching ``READY`` attachment on
        attach timeout within *timeout_sec*. On ``TARGET_IN_USE``, never detaches another source or
        mode: a matching ``FAILED`` attachment is detached and retried once, a
        writable open detaches a leftover matching ``READY`` writable mount and
        re-attaches cleanly once, while a found unfiltered read-only mount
        (reused or re-pinned) and any mount reused by a read-only open or
        fallback are not owned (a direct read attach moved in place by the
        daemon is owned).

        Args:
            client: Synchronous Hot Load client used for attach, commit, and
                detach requests.
            source: A BDN volume ref, ``bdn:<namespace>/<volume>`` optionally
                pinned with ``@<digest>`` or ``:<tag>``.
            target: One directory name below ``/bdn/mounts``.
            tag: Tag the writer means to publish, and the default tag for
                :meth:`commit` when *tags* is ``None``. Ignored on attach when
                *writable* is ``False`` or on read-only fallback.
            writable: Whether to request a writable mount. When ``False``,
                attaches read-only and ignores the write arguments (*tag*,
                *if_missing*, *claim_key*, *on_abort*, *recovery_ttl_sec*,
                *durability*, *write_buffer_bytes*).
            timeout_sec: Overall bound on opening the volume, including
                read-only fallback and timeout adoption. Defaults to the
                client's request timeout.
            fail_open: When ``True``, log a warning, call *on_error* if set,
                and return ``None`` on :class:`HotLoadError`. Also inherited
                as the default for :meth:`commit`.
            on_error: Optional callback invoked with the suppressed
                :class:`HotLoadError` whenever a fail-open :meth:`open`,
                fail-open :meth:`commit`, or best-effort detach (including
                :meth:`close`) fails.
            if_missing: Defaults to ``"empty"``, mounting an empty tree when
                *source* does not resolve; pass ``None`` to fail with
                ``SOURCE_RESOLUTION_FAILED`` instead. Ignored when *writable*
                is ``False``.
            claim_key: Upload claim key for an empty seed; see
                :meth:`HotLoadClient.attach`. Ignored when *writable* is
                ``False``.
            on_abort: What uncommitted writes become if the pod goes away
                (``"recover"`` or ``"discard"``). Ignored when *writable* is
                ``False``.
            recovery_ttl_sec: Lifetime of a recovery version in seconds.
                Ignored when *writable* is ``False``.
            durability: What ``fsync`` promises on the mount (``"fsync"`` or
                ``"commit"``). Ignored when *writable* is ``False``.
            write_buffer_bytes: Unsealed write buffer bound in bytes. Ignored
                when *writable* is ``False``.
            cancel: Optional :class:`threading.Event` or zero-arg predicate
                returning ``True`` to abort opening early. Checked between
                reads and after response headers arrive, so it cannot interrupt
                a request still waiting for headers (bounded by the request
                timeout).

        Returns:
            A :class:`SharedVolume`, or ``None`` when *fail_open* is ``True``
            and a :class:`HotLoadError` occurs.

        Raises:
            ValueError: Invalid arguments (e.g. non-positive or NaN
                *timeout_sec*).
            HotLoadError: Attach failed and *fail_open* is ``False``.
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
                client,
                source,
                target,
                writable,
                write_kwargs,
                deadline,
                cancel=cancel,
                on_error=on_error,
                stacklevel=4,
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
            _token=_OPEN_TOKEN,
            client=client,
            source=source,
            target=target,
            att=att,
            writable=is_rw,
            fallback_reason=reason,
            fail_open=fail_open,
            owns=owns,
            write_kwargs=write_kwargs,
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

        Args:
            apply_changes: Callback called with the mount path to write
                changes; return ``True`` to commit or ``False`` to skip. May
                be called again on a fresh mount after ``REF_MOVED``.
            tags: Tags to set on the committed version. When ``None``,
                inherits the *tag* passed to :meth:`open` (or no tags if
                *tag* was ``None``). Pass an empty sequence ``()`` to publish
                without tags.
            update_head: Whether the version becomes the volume's head.
            expect: Expected ref digests before moving; see
                :meth:`HotLoadClient.commit`. When set, ``REF_MOVED`` is not
                retried.
            timeout_sec: Overall bound on waiting for the commit lock,
                committing, and any ``REF_MOVED`` recovery. Defaults to the
                client's request timeout.
            fail_open: When ``True``, suppress :class:`HotLoadError` (logging
                a warning, calling *on_error* if set on :meth:`open`, and
                returning ``None``). Inherits the :meth:`open` setting when
                ``None``.
            poll_interval_sec: Pause between status polls while waiting for
                the commit to settle and between ``COMMIT_IN_FLIGHT`` detach
                retries during recovery or cleanup.
            cancel: Optional :class:`threading.Event` or zero-arg predicate
                returning ``True`` to abort waiting early. Checked between
                reads and after response headers arrive, so it cannot interrupt
                a request still waiting for headers (bounded by the request
                timeout).

        Returns:
            The :class:`CommittedVersion`, or ``None`` when read-only, when
            *apply_changes* returns ``False``, or when fail-open suppresses a
            :class:`HotLoadError`.

        Raises:
            TypeError: *tags* is a single string instead of a sequence of tag
                names.
            ValueError: Invalid *timeout_sec* or *poll_interval_sec*.
            HotLoadError: Commit failed and *fail_open* is ``False``.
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
                    self._cleanup_if_closed(poll_interval_sec, cancel=cancel)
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
        ``DISCARD_INCOMPLETE``, and ``UNAVAILABLE``, respects
        *poll_interval_sec* and *cancel*, and can be retried if detach fails.
        Calling it again, or in a process forked after :meth:`open`, changes
        nothing. Always fails open on :class:`HotLoadError` (logging a warning
        and calling *on_error* if set on :meth:`open`) and returns ``None``.

        Args:
            timeout_sec: Bound on waiting for an in-flight commit and
                detaching an owned attachment. Defaults to
                ``min(client.options.request_timeout_sec, 10.0)``.
            poll_interval_sec: Pause between ``COMMIT_IN_FLIGHT`` detach
                retries when the daemon does not specify ``retry_after_sec``.
            cancel: Optional :class:`threading.Event` or zero-arg predicate
                returning ``True`` to abort waiting early. Checked between
                reads and after response headers arrive, so it cannot interrupt
                a request still waiting for headers (bounded by the request
                timeout).

        Raises:
            ValueError: Invalid *timeout_sec* or *poll_interval_sec*.
        """
        if poll_interval_sec is not None:
            _poll_interval(poll_interval_sec)
        bound = (
            min(self._client.options.request_timeout_sec, _DEFAULT_CLOSE_TIMEOUT_SEC)
            if timeout_sec is None
            else timeout_sec
        )
        deadline = _deadline(self._client.options, bound)
        # A forked child shares the mount path but must not detach the parent's mount.
        if os.getpid() != self._pid:
            self._closed = True
            return
        with self._lock:
            if self._commit_owner == threading.get_ident():
                self._record_deferred_close(deadline, poll_interval_sec, cancel)
                return
            if not self._owns_attachment or (
                self._detached and self._commit_owner is None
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
                self._record_deferred_close(deadline, poll_interval_sec, cancel)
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

    def _record_deferred_close(
        self,
        deadline: float,
        poll_interval_sec: float | None,
        cancel: _Cancel | None,
    ) -> None:
        self._closed = True
        self._close_deadline = (
            deadline
            if self._close_deadline is None
            else max(self._close_deadline, deadline)
        )
        if poll_interval_sec is not None:
            self._close_poll_interval = poll_interval_sec
        if cancel is not None:
            self._close_cancel = _combine_cancel(self._close_cancel, cancel)

    def _cleanup_if_closed(
        self,
        poll_interval_sec: float | None,
        *,
        cancel: _Cancel | None = None,
    ) -> None:
        if os.getpid() != self._pid:
            return
        try:
            with self._lock:
                if self._cleanup_attempted or not (
                    self._closed and not self._detached and self._owns_attachment
                ):
                    return
                detach_id = self._attachment.id
                cleanup_deadline = max(
                    time.monotonic() + _CLEANUP_TIMEOUT_SEC,
                    self._close_deadline or 0.0,
                )
                effective_poll = (
                    self._close_poll_interval
                    if self._close_poll_interval is not None
                    else poll_interval_sec
                )
                effective_cancel = _combine_cancel(cancel, self._close_cancel)
            if _best_effort_detach(
                self._client,
                detach_id,
                self._target,
                cleanup_deadline,
                poll_interval_sec=effective_poll,
                cancel=effective_cancel,
                on_error=self._on_error,
            ):
                with self._lock:
                    if self._attachment.id == detach_id:
                        self._detached = True
        finally:
            with self._lock:
                self._commit_owner = None
                self._close_deadline = None
                self._close_poll_interval = None
                self._close_cancel = None
                self._cleanup_attempted = False

    def _retry_after_ref_moved(
        self,
        old_id: str,
        apply_changes: Callable[[Path], bool],
        commit_tags: tuple[str, ...],
        update_head: bool,
        deadline: float,
        *,
        poll_interval_sec: float | None,
        cancel: _Cancel | None,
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
        if _is_cancelled(cancel):
            with self._lock:
                self._closed = True
            raise HotLoadTimeoutError(f"commit of {self._target!r} was cancelled")
        if time.monotonic() >= deadline:
            with self._lock:
                self._closed = True
            raise HotLoadTimeoutError(
                f"attach of {self._source} ({self._target!r}) ran out of time"
            )
        try:
            fresh = _attach_or_adopt(
                self._client,
                self._source,
                self._target,
                AttachmentMode.WRITABLE,
                deadline,
                self._write_kwargs,
                cleanup_failed=False,
                stop_on_codes=_WRITE_REFUSAL_CODES,
                cancel=cancel,
                on_error=self._on_error,
            )
        except HotLoadError as err:
            leaked: VolumeAttachment | None = None
            candidate: VolumeAttachment | None = None
            cleanup_deadline = time.monotonic() + _CLEANUP_TIMEOUT_SEC
            if isinstance(err, HotLoadAttachError):
                candidate = err.attachment
            elif isinstance(err, (HotLoadTimeoutError, HotLoadConnectionError)):
                try:
                    atts = self._client._list_attachments(
                        deadline=cleanup_deadline, max_retries=0
                    )
                except HotLoadError:
                    atts = ()
                candidate = _matching_ready(
                    atts, self._target, self._source, mode=AttachmentMode.WRITABLE
                ) or _matching_failed(
                    atts, self._target, self._source, mode=AttachmentMode.WRITABLE
                )
            if (
                candidate is not None
                and candidate.id != old_id
                and not _best_effort_detach(
                    self._client,
                    candidate.id,
                    self._target,
                    cleanup_deadline,
                    poll_interval_sec=poll_interval_sec,
                    on_error=self._on_error,
                )
            ):
                leaked = candidate
            with self._lock:
                self._closed = True
                if leaked is not None:
                    self._attachment = leaked
                    self._detached = False
                    self._owns_attachment = True
                    self._cleanup_attempted = True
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
    cancel: _Cancel | None = None,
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
    *,
    cancel: _Cancel | None = None,
    on_error: Callable[[HotLoadError], None] | None = None,
    stacklevel: int = 4,
) -> tuple[VolumeAttachment, bool, str | None, bool]:
    mode = AttachmentMode.WRITABLE if writable else AttachmentMode.READ
    reason: str | None = None
    prior_err: HotLoadError | None = None
    retried_in_use = False
    while True:
        try:
            extra = write_kwargs if mode is AttachmentMode.WRITABLE else {}
            stop_on = (
                _WRITE_REFUSAL_CODES if mode is AttachmentMode.WRITABLE else frozenset()
            )
            att = _attach_or_adopt(
                client,
                source,
                target,
                mode,
                deadline,
                extra,
                stop_on_codes=stop_on,
                cancel=cancel,
                on_error=on_error,
                stacklevel=stacklevel + 1,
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
                    try:
                        atts = client._list_attachments(
                            deadline=deadline, cancel=cancel
                        )
                    except HotLoadError as list_err:
                        raise list_err from prior_err
                    if (
                        held := next((a for a in atts if a.target == target), None)
                    ) is not None:
                        if (
                            existing := _matching_ready(atts, target, source)
                        ) is not None and (
                            existing.mode is AttachmentMode.WRITABLE
                            or not (existing.include or existing.exclude)
                        ):
                            return existing, False, reason, False
                        if (
                            held.state is AttachmentState.FAILED
                            and (
                                failed := _matching_failed(
                                    atts, target, source, mode=mode
                                )
                            )
                            is not None
                            and not retried_in_use
                        ):
                            retried_in_use = True
                            logger.warning(
                                "target %r holds FAILED attachment %s of %s; detaching and retrying",
                                target,
                                failed.id,
                                source,
                            )
                            try:
                                _detach_with_retry(
                                    client, failed.id, deadline, cancel=cancel
                                )
                            except HotLoadError as detach_err:
                                raise detach_err from prior_err
                            continue
                        raise HotLoadAPIError(
                            409,
                            "TARGET_IN_USE",
                            f"Hot Load target {target!r} is already in use",
                            False,
                        ) from prior_err
                    continue
                if err.code == "TARGET_IN_USE" and not retried_in_use:
                    atts = client._list_attachments(deadline=deadline, cancel=cancel)
                    if (
                        failed := _matching_failed(atts, target, source, mode=mode)
                    ) is not None:
                        retried_in_use = True
                        logger.warning(
                            "target %r holds FAILED attachment %s of %s; detaching and retrying",
                            target,
                            failed.id,
                            source,
                        )
                        _detach_with_retry(client, failed.id, deadline, cancel=cancel)
                        continue
                    existing = _matching_ready(atts, target, source)
                    if existing is not None:
                        if existing.mode is AttachmentMode.WRITABLE:
                            if mode is AttachmentMode.READ:
                                return existing, False, reason, False
                            retried_in_use = True
                            logger.warning(
                                "target %r holds leftover writable attachment %s of %s; detaching and re-attaching",
                                target,
                                existing.id,
                                source,
                            )
                            _detach_with_retry(
                                client, existing.id, deadline, cancel=cancel
                            )
                            continue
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
                                cancel=cancel,
                                stacklevel=stacklevel + 1,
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
    cancel: _Cancel | None = None,
    on_error: Callable[[HotLoadError], None] | None = None,
    stacklevel: int = 4,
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
            stacklevel=stacklevel + 1,
            **extra,
        )
    except HotLoadAttachError as err:
        if cleanup_failed:
            _best_effort_detach(
                client,
                err.attachment.id,
                target,
                time.monotonic() + _CLEANUP_TIMEOUT_SEC,
                cancel=cancel,
                on_error=on_error,
            )
        raise
    except HotLoadTimeoutError:
        if not allow_adopt or _is_cancelled(cancel) or time.monotonic() >= deadline:
            raise
        try:
            atts = client._list_attachments(
                deadline=deadline, max_retries=0, cancel=cancel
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
        or _canonical_source(att.source) != _canonical_source(source)
    ):
        return None
    if mode is not None and (
        att.mode is not mode
        or (mode is AttachmentMode.READ and bool(att.include or att.exclude))
    ):
        return None
    return att


def _matching_failed(
    attachments: Sequence[VolumeAttachment],
    target: str,
    source: str,
    *,
    mode: AttachmentMode,
) -> VolumeAttachment | None:
    att = next((a for a in attachments if a.target == target), None)
    if (
        att is None
        or att.state is not AttachmentState.FAILED
        or att.mode is not mode
        or _canonical_source(att.source) != _canonical_source(source)
        or att.include
        or att.exclude
    ):
        return None
    return att


def _detach_with_retry(
    client: HotLoadClient,
    attachment_id: str,
    deadline: float,
    *,
    poll_interval_sec: float | None = None,
    cancel: _Cancel | None = None,
) -> None:
    while True:
        if _is_cancelled(cancel):
            raise HotLoadTimeoutError(f"detach of {attachment_id} was cancelled")
        try:
            client._detach(
                attachment_id,
                deadline=deadline,
                stop_on_codes=_DETACH_RETRY_CODES,
                cancel=cancel,
            )
            return
        except HotLoadAPIError as err:
            if err.code == "NOT_FOUND" or err.status_code == 404:
                return
            if err.code not in _DETACH_RETRY_CODES:
                raise
            if err.retry_after_sec is not None:
                pause = max(
                    client.options.retry_interval_sec,
                    err.retry_after_sec,
                    _MIN_DETACH_RETRY_SEC,
                )
            elif poll_interval_sec is not None:
                pause = poll_interval_sec
            else:
                pause = max(
                    client.options.retry_interval_sec, _COMMIT_IN_FLIGHT_POLL_SEC
                )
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
    cancel: _Cancel | None = None,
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


def _combine_cancel(a: _Cancel | None, b: _Cancel | None) -> _Cancel | None:
    if a is None:
        return b
    if b is None:
        return a
    return lambda: _is_cancelled(a) or _is_cancelled(b)


def _canonical_source(text: str) -> str:
    ref = text.strip()
    if not ref.startswith("bdn:"):
        return ref
    ns, sep, tail = ref[4:].partition("/")
    if not sep:
        return f"bdn:{ns.lower()}"
    vol_part, path_sep, path_tail = tail.partition("/")
    if (at := vol_part.find("@")) >= 0:
        digest = vol_part[at + 1 :].lower()
        if hex_digest := digest.removeprefix("b3:"):
            digest = f"b3:{hex_digest}"
        vol_sel = f"{vol_part[:at].lower()}@{digest}"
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
