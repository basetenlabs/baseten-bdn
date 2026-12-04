"""GPU snapshot hooks for a model running on Baseten.

With GPU snapshots on (``runtime.gpu_snapshot.enabled`` in the truss config),
Baseten captures a model's container once it is up and starts later replicas
from that capture instead of loading the model again. Call :func:`register`
to prepare the model for the capture and pick it up again afterwards, such as
by freeing GPU memory it can rebuild, so the snapshot is smaller.
"""

from baseten.bdn.snapshot._registration import Registration, register
from baseten.bdn.snapshot._server import SnapshotError

__all__ = ["Registration", "SnapshotError", "register"]
