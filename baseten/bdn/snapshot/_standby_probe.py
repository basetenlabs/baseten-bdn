"""The last module a :class:`~baseten.bdn.snapshot.Standby` imports, after its
preload: whether the CUDA driver was initialised there. Standard library only.

A child forked from that process cannot tell, since a driver call there fails
whatever the parent did, so the answer is taken here and read from a child.
"""

import ctypes
import os
import sys

CUDA_ERROR_NOT_INITIALIZED = 3


def _driver_initialized() -> bool:
    """Whether cuInit ran. A driver call made before cuInit returns
    CUDA_ERROR_NOT_INITIALIZED and initialises nothing, and RTLD_NOLOAD leaves
    libcuda unloaded when nothing loaded it."""
    if sys.platform != "linux":
        return False
    try:
        libcuda = ctypes.CDLL("libcuda.so.1", mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    except OSError:
        return False
    count = ctypes.c_int()
    return libcuda.cuDeviceGetCount(ctypes.byref(count)) != CUDA_ERROR_NOT_INITIALIZED


DRIVER_INITIALIZED = _driver_initialized()
