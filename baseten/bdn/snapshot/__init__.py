"""GPU snapshot hooks for a model running on Baseten.

With GPU snapshots on (``runtime.gpu_snapshot.enabled`` in the truss config),
Baseten captures a model's container once it is up and starts later replicas
from that capture instead of loading the model again. A hook server lets the
model prepare for the capture and pick it up again afterwards, such as by
freeing GPU memory it can rebuild, so the snapshot is smaller.
:class:`HookServer` runs plain functions and :class:`AsyncHookServer` runs
async ones.

A server that drops a GPU process at pause and starts it again at resume, such
as an MPS client, has helpers for that: :func:`pause_time_left` bounds slow work
in ``pause``, :class:`Standby` keeps the process's imports in the capture, and
:func:`leave_mps` with :func:`mps_client` keeps every other process off
Baseten's MPS daemon.
"""

from baseten.bdn.snapshot._hooks import AsyncHookServer, HookServer, pause_time_left
from baseten.bdn.snapshot._mps import leave_mps, mps_client
from baseten.bdn.snapshot._server import SnapshotError
from baseten.bdn.snapshot._standby import Standby

__all__ = [
    "AsyncHookServer",
    "HookServer",
    "SnapshotError",
    "Standby",
    "leave_mps",
    "mps_client",
    "pause_time_left",
]
