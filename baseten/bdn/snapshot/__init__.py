"""GPU snapshot hooks for a model running on Baseten.

With GPU snapshots on (``runtime.gpu_snapshot.enabled`` in the truss config),
Baseten captures a model's container once it is up and starts later replicas
from that capture instead of loading the model again. A hook server lets the
model prepare for the capture and pick it up again afterwards, such as by
freeing GPU memory it can rebuild, so the snapshot is smaller.
:class:`HookServer` runs plain functions and :class:`AsyncHookServer` runs
async ones.
"""

from baseten.bdn.snapshot._hooks import AsyncHookServer, HookServer
from baseten.bdn.snapshot._server import SnapshotError

__all__ = ["AsyncHookServer", "HookServer", "SnapshotError"]
