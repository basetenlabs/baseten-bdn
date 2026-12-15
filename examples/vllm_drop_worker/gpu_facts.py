"""Keeps vLLM's imports off CUDA outside the GPU worker.

The capture cannot hold an MPS client, so with the worker dropped no process may
have initialised CUDA, or opened a GPU device file, which pins the snapshot to
the GPU it was captured on. Importing flashinfer asks torch about the GPU
(gdn_kernels and kda_kernels in 0.6.14, and tvm_ffi's torch.cuda.is_available()),
and CUTLASS's DSL, which flashinfer imports, asks the driver; CUTE_DSL_ARCH does
not stop it. :func:`answering`
makes both answer from facts that :func:`read` asked the driver for in a short
child process.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.machinery
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from types import SimpleNamespace

# "<SM count>,<major>,<minor>", set by start.py and inherited by the engine
# core and the standby.
FACTS_ENV = "DROP_WORKER_GPU"
QUERY_TIMEOUT_SEC = 60
_QUERY = """
import ctypes, sys
cuda = ctypes.CDLL("libcuda.so.1")
def check(name, *args):
    code = getattr(cuda, name)(*args)
    if code:
        sys.exit(f"{name} returned {code}")
check("cuInit", 0)
device = ctypes.c_int()
check("cuDeviceGet", ctypes.byref(device), 0)
values = []
# Multiprocessor count, compute capability major and minor.
for attribute in (16, 75, 76):
    value = ctypes.c_int()
    check("cuDeviceGetAttribute", ctypes.byref(value), attribute, device)
    values.append(value.value)
print(",".join(map(str, values)))
"""


def read() -> str:
    """The GPU's facts, asked of the driver in a child process, so this one
    never initialises CUDA."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", _QUERY],
        capture_output=True,
        check=False,
        text=True,
        timeout=QUERY_TIMEOUT_SEC,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"the GPU query exited {result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout.strip()


@contextlib.contextmanager
def answering(facts: str) -> Iterator[None]:
    """While the block runs, torch and CUTLASS answer questions about the GPU
    from ``facts``; afterwards torch answers itself again. Import what asks
    inside the block: a module imported later asks the real GPU."""
    import torch

    sm_count, major, minor = (int(value) for value in facts.split(","))
    functions = {
        "is_available": lambda: True,
        "device_count": _device_node_count,
        "get_device_capability": lambda device=None: (major, minor),
        "get_device_properties": lambda device=None: SimpleNamespace(
            multi_processor_count=sm_count, major=major, minor=minor
        ),
        # Used with PYTORCH_NVML_BASED_CUDA_CHECK; NVML's count leaves
        # /dev/nvidia* files open, which the capture cannot hold.
        "_device_count_nvml": _device_node_count,
    }
    originals = {name: getattr(torch.cuda, name, None) for name in functions}
    finder = _CutlassCapability(major, minor)
    sys.meta_path.insert(0, finder)
    for name, function in functions.items():
        if originals[name] is not None:
            setattr(torch.cuda, name, function)
    try:
        yield
    finally:
        for name, original in originals.items():
            if original is not None:
                setattr(torch.cuda, name, original)
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)


def _device_node_count() -> int:
    """The GPUs the container sees, from its /dev/nvidia<N> nodes, without
    opening one."""
    return sum(1 for name in os.listdir("/dev") if re.fullmatch(r"nvidia[0-9]+", name))


class _CutlassCapability(importlib.abc.MetaPathFinder):
    """Replaces CUTLASS's runtime.cuda.get_compute_capability_major_minor once
    that module runs, before the DSL binds the name."""

    module = "cutlass.base_dsl.runtime.cuda"

    def __init__(self, major: int, minor: int) -> None:
        self.capability = (major, minor)

    def find_spec(self, name, path, target=None):
        if name != self.module:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module
        capability = self.capability

        def exec_module(module):
            run(module)
            module.get_compute_capability_major_minor = lambda device_id=0: capability

        spec.loader.exec_module = exec_module
        return spec
