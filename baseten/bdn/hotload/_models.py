from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AttachmentState(StrEnum):
    """Whether the node bound the volume view below ``/bdn/mounts``.

    The daemon journals an attachment as ``FAILED`` until the bind succeeds and
    keeps that record if the request is interrupted, so a ``FAILED``
    attachment may be an abandoned attach that still holds its target name.
    Detach it before attaching to that target again.
    """

    READY = "READY"
    FAILED = "FAILED"


class AttachmentMode(StrEnum):
    """Whether an attachment is a read-only view or a writable mount."""

    READ = "read"
    WRITABLE = "writable"


class WriteState(StrEnum):
    """Where a writable mount's writes are.

    ``OPEN`` until the first commit. ``COMMITTING`` from a commit until the
    origin holds the version, then ``COMMITTED``. ``FAILED`` when the commit
    was refused for good or the writes were discarded. ``COMMITTED`` and
    ``FAILED`` stay until the next commit starts.
    """

    OPEN = "open"
    COMMITTING = "committing"
    COMMITTED = "committed"
    FAILED = "failed"


class CommittedVersion(BaseModel):
    """The version a commit published."""

    model_config = ConfigDict(frozen=True)

    digest: str
    """The version's manifest digest, ``b3:<hex>``."""

    sequence: int = Field(ge=0)
    """The volume's version sequence number."""

    tags: tuple[str, ...] = ()
    """The tags the commit set."""


class WriteError(BaseModel):
    """Why a commit failed.

    A daemon that reports a code sends ``{"code", "message", "retryable"}``.
    An older one sends the reason as text alone, which parses to a
    ``WriteError`` with only ``message`` set.
    """

    model_config = ConfigDict(frozen=True)

    code: str | None = None
    """What failed, such as ``REF_MOVED``. ``None`` from a daemon that gives
    only text; the reason is then inside ``message``."""

    message: str
    """The reason as the daemon words it."""

    retryable: bool | None = None
    """Whether the same commit again can publish. ``None`` when the daemon
    did not say."""

    def __str__(self) -> str:
        return self.message if self.code is None else f"{self.code}: {self.message}"


class WriteStatus(BaseModel):
    """A writable attachment's write status, read from its mount.

    Byte counts cross the wire as decimal strings and parse to ``int``.
    """

    model_config = ConfigDict(frozen=True)

    state: WriteState

    files_open_for_write: int = Field(ge=0)
    """Files the workload holds open for writing."""

    files_closing: int = Field(default=0, ge=0)
    """Files whose last descriptor closed and whose content is still sealing."""

    bytes_written: int = Field(ge=0)
    """Bytes the mount has accepted since it opened."""

    bytes_dirty: int = Field(ge=0)
    """Bytes in the mount's buffers, not yet sealed."""

    write_buffer_bytes: int | None = Field(default=None, ge=0)
    """The buffer bound the attach set, if it set one."""

    bytes_staged: int = Field(ge=0)
    """Bytes sealed and waiting for or in upload."""

    bytes_uploaded: int = Field(ge=0)
    """Bytes at origin."""

    upload_rate_bytes_per_sec: int = Field(ge=0)

    committed: CommittedVersion | None = None
    """The last version a commit published, once one has."""

    error: WriteError | None = None
    """Why the commit failed, when ``state`` is ``FAILED``."""

    @field_validator("error", mode="before")
    @classmethod
    def _error_from_text(cls, value: object) -> object:
        return {"message": value} if isinstance(value, str) else value


class VolumeAttachment(BaseModel):
    """One attached volume view, as the node reports it.

    Mirrors the daemon's resource. Unknown fields are ignored because the
    daemon and this package ship in different images; unknown ``state`` or
    ``update_policy`` values are rejected, since the caller cannot act on them.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    """Attachment id, ``vol_<ulid>``. Scoped to this pod."""

    revision: int = Field(ge=0)
    """Node-local change counter; increases on every attachment change."""

    source: str
    """The volume ref as requested, e.g. ``bdn:adapters/sql-lora``."""

    pinned_source: str | None = None
    """The resolved, immutable ref the attachment mounted, carrying a full
    digest. Always set for a read attachment. ``None`` for a writable
    attachment seeded empty because its source did not exist."""

    target: str
    """Directory name below ``/bdn/mounts``."""

    path: str
    """Container path of the attached view, ``/bdn/mounts/<target>``."""

    state: AttachmentState

    update_policy: Literal["pinned", "watch"] | None = None
    """The daemon's applied policy. ``None`` means an older response did not
    report it; it does not confirm either pinning or watching."""

    include: tuple[str, ...] = ()
    """Glob filters the view was narrowed to; empty means the whole volume."""

    exclude: tuple[str, ...] = ()

    mode: AttachmentMode = AttachmentMode.READ

    write: WriteStatus | None = None
    """A writable attachment's write status. Only ``get_attachment`` carries
    it, and only while the mount answers."""

    @model_validator(mode="after")
    def _read_attachments_are_pinned(self) -> Self:
        if self.mode is AttachmentMode.READ and self.pinned_source is None:
            raise ValueError("a read attachment carries pinned_source")
        return self


class ErrorBody(BaseModel):
    """The error body the daemon returns on a non-2xx status.

    Unknown fields are ignored so an additive daemon field can never turn a
    retryable error into a protocol error.
    """

    code: str
    message: str
    retryable: bool
    retry_after_sec: float | None = None

    @field_validator("retry_after_sec", mode="before")
    @classmethod
    def _drop_unusable_wait(cls, value: object) -> float | None:
        # A malformed hint must not hide the error it rides on.
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            return None
        try:
            wait = float(value)
        except ValueError:
            return None
        return wait if math.isfinite(wait) and wait >= 0 else None


class HotLoadError(Exception):
    """Base class for every error raised by the Hot Load client."""


class HotLoadConnectionError(HotLoadError):
    """The pod's Hot Load socket could not complete the request.

    Raised when the socket is missing (the pod is not opted in to Hot Load),
    refuses connections, or drops mid-request. The message says whether the
    daemon may have seen the request.
    """


class HotLoadTimeoutError(HotLoadError):
    """The daemon did not answer within the request timeout.

    For an attach this does not mean the attach failed: the daemon may have
    finished it, or abandoned it and left a ``FAILED`` attachment holding the
    target name. Inspect ``list_attachments`` and detach any leftover before
    retrying.
    """


class HotLoadProtocolError(HotLoadError):
    """The daemon's response does not match the Hot Load API contract."""


class HotLoadAPIError(HotLoadError):
    """The daemon rejected a request.

    ``code`` is the stable identifier to branch on; ``message`` is for humans.
    ``retryable`` is the daemon's own judgement and drives the client's retries.
    ``retry_after_sec`` is how long the daemon asks the caller to wait before
    trying again, when it says, as with ``CLAIM_HELD``.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retryable: bool,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(status_code, code, message, retryable, retry_after_sec)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after_sec = retry_after_sec

    def __str__(self) -> str:
        return f"Hot Load request failed with HTTP {self.status_code} ({self.code}): {self.message}"


class HotLoadAttachError(HotLoadError):
    """The daemon answered the attach with a ``FAILED`` attachment.

    The attachment still holds its target name. Detach it by id, then attach
    again.
    """

    def __init__(self, attachment: VolumeAttachment) -> None:
        super().__init__(attachment)
        self.attachment = attachment

    def __str__(self) -> str:
        attachment = self.attachment
        return (
            f"Hot Load attachment {attachment.id} for {attachment.source} at "
            f"{attachment.path} is {attachment.state.value}; detach it before retrying"
        )


class HotLoadWatchNotConfirmedError(HotLoadError):
    """The daemon returned a ready attachment without confirming watching.

    ``attachment`` retains the returned id and path. The attach may already
    have created or moved a mount; inspect it or detach it by id. The client
    neither retries nor detaches automatically.
    """

    def __init__(self, attachment: VolumeAttachment) -> None:
        super().__init__(attachment)
        self.attachment = attachment

    def __str__(self) -> str:
        attachment = self.attachment
        reported = (
            "did not report an update policy"
            if attachment.update_policy is None
            else f"reported update_policy={attachment.update_policy!r}"
        )
        return (
            f"Watching was not confirmed for Hot Load attachment {attachment.id} "
            f"at {attachment.path}: the daemon {reported}. "
            "The attachment may remain mounted; inspect or detach it by id."
        )


class HotLoadCommitError(HotLoadError):
    """A commit of a writable attachment published no version.

    Raised when the mount reports the commit ``FAILED``, with the reason in
    ``write.error``, or reports ``OPEN``, which means it holds no commit.
    ``code`` names the failure, such as ``REF_MOVED`` for a ref that moved
    since the mount was seeded. A daemon that gives the reason as text alone
    leaves ``code`` ``None``, and the name is then inside the message. The
    mount keeps its writes after a failed commit, and a later commit can
    publish them.

    Two cases carry a ``reason`` of the client's own. The attachment turned
    ``FAILED`` during the wait, with no ``write`` block to report; the error
    then carries the commit's ``idempotency_key`` for a later call. Or the
    mount reports a version without a tag this commit asked for, which is a
    later commit's: the status names no commit, so this one's version is not
    available from it.
    """

    def __init__(
        self,
        attachment_id: str,
        write: WriteStatus | None,
        reason: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        super().__init__(attachment_id, write, reason, idempotency_key)
        self.attachment_id = attachment_id
        self.write = write
        self.reason = reason
        self.idempotency_key = idempotency_key

    @property
    def code(self) -> str | None:
        """The daemon's code for a failed commit, when it reported one."""
        error = None if self.write is None else self.write.error
        return None if error is None else error.code

    @property
    def retryable(self) -> bool | None:
        """Whether the same commit again can publish, when the daemon said."""
        error = None if self.write is None else self.write.error
        return None if error is None else error.retryable

    def __str__(self) -> str:
        if self.reason is not None or self.write is None:
            return (
                f"Hot Load commit of {self.attachment_id} gave no version: "
                f"{self.reason or 'no reason given'}"
            )
        if self.write.state is WriteState.OPEN:
            return f"Hot Load attachment {self.attachment_id} holds no commit"
        return (
            f"Hot Load commit of {self.attachment_id} is {self.write.state.value}: "
            f"{self.write.error or 'no reason given'}"
        )


class HotLoadCommitTimeoutError(HotLoadTimeoutError):
    """A commit did not finish within its timeout, or its request was cut off.

    The commit may have started on the node, and may still finish. Call
    ``commit`` again with the same arguments and ``idempotency_key``: the
    daemon starts the commit if it never saw it, and otherwise answers the
    commit that ran or is running. A new key would start another commit.
    """

    def __init__(self, message: str, attachment_id: str, idempotency_key: str) -> None:
        super().__init__(message, attachment_id, idempotency_key)
        self.message = message
        self.attachment_id = attachment_id
        self.idempotency_key = idempotency_key

    def __str__(self) -> str:
        return self.message
