"""Client for the pod-local BDN Hot Load API.

Use :class:`HotLoadClient` or :class:`AsyncHotLoadClient` from inside an
opted-in model pod to attach BDN volumes below ``/bdn/mounts`` at runtime,
read-only or writable, and to commit a writable attachment as a new version.
"""

from baseten.bdn.hotload._client import (
    AsyncHotLoadClient,
    HotLoadClient,
    HotLoadClientOptions,
)
from baseten.bdn.hotload._models import (
    AttachmentMode,
    AttachmentState,
    CommittedVersion,
    HotLoadAPIError,
    HotLoadAttachError,
    HotLoadCommitError,
    HotLoadCommitTimeoutError,
    HotLoadConnectionError,
    HotLoadError,
    HotLoadProtocolError,
    HotLoadTimeoutError,
    VolumeAttachment,
    WriteError,
    WriteState,
    WriteStatus,
)
from baseten.bdn.hotload._shared import SharedVolume

__all__ = [
    "AsyncHotLoadClient",
    "AttachmentMode",
    "AttachmentState",
    "CommittedVersion",
    "HotLoadAPIError",
    "HotLoadAttachError",
    "HotLoadClient",
    "HotLoadClientOptions",
    "HotLoadCommitError",
    "HotLoadCommitTimeoutError",
    "HotLoadConnectionError",
    "HotLoadError",
    "HotLoadProtocolError",
    "HotLoadTimeoutError",
    "SharedVolume",
    "VolumeAttachment",
    "WriteError",
    "WriteState",
    "WriteStatus",
]
