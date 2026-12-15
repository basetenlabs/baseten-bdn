from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

MPS_PIPE_DIRECTORY_ENV = "CUDA_MPS_PIPE_DIRECTORY"
# Where leave_mps() keeps the pipe directory for mps_client().
HIDDEN_MPS_PIPE_DIRECTORY_ENV = "SNAPSHOT_MPS_PIPE_DIRECTORY"
# The pipe directory of the MPS daemon Baseten runs beside the model.
PLATFORM_MPS_PIPE_DIRECTORY = "/run/snapshot-mps/pipe"


def leave_mps() -> None:
    """Makes CUDA in this process, and in the processes it starts later, run
    without Baseten's MPS daemon.

    The capture fails while any process is still a client of that daemon, so a
    server that drops its GPU process at pause calls this once at the start,
    before anything initialises CUDA, and starts its GPU process inside
    :func:`mps_client`. Only the platform daemon is left: an MPS daemon the
    model runs itself, or no MPS at all, leaves this a no-op.
    """
    if os.environ.get(MPS_PIPE_DIRECTORY_ENV) != PLATFORM_MPS_PIPE_DIRECTORY:
        return
    os.environ[HIDDEN_MPS_PIPE_DIRECTORY_ENV] = os.environ.pop(MPS_PIPE_DIRECTORY_ENV)


@contextlib.contextmanager
def mps_client() -> Iterator[None]:
    """Processes started inside the block run as clients of Baseten's MPS
    daemon again, after :func:`leave_mps`; this process does not use CUDA inside
    it. Outside the block the environment is as it was. Without
    :func:`leave_mps` it changes nothing."""
    pipe_directory = os.environ.get(HIDDEN_MPS_PIPE_DIRECTORY_ENV)
    if pipe_directory is None:
        yield
        return
    previous = os.environ.get(MPS_PIPE_DIRECTORY_ENV)
    os.environ[MPS_PIPE_DIRECTORY_ENV] = pipe_directory
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(MPS_PIPE_DIRECTORY_ENV, None)
        else:
            os.environ[MPS_PIPE_DIRECTORY_ENV] = previous
