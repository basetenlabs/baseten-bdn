"""Runs vLLM with its GPU worker dropped at pause and respawned at resume.

python start.py <the arguments of vllm serve>
"""

import contextlib
import os
import sys

import gpu_facts

from baseten.bdn import snapshot

# Before vLLM is imported: only the worker may use CUDA, and so be an MPS
# client. The engine core, forked from this process, inherits all of this.
snapshot.leave_mps()
os.environ[gpu_facts.FACTS_ENV] = gpu_facts.read()
with gpu_facts.answering(os.environ[gpu_facts.FACTS_ENV]):
    with contextlib.suppress(ImportError):
        import flashinfer  # noqa: F401
    from drop_worker import EXECUTOR, DropWorker

    from baseten.bdn.snapshot.adapters import vllm

if __name__ == "__main__":
    vllm.serve(
        [*sys.argv[1:], "--distributed-executor-backend", EXECUTOR],
        release=DropWorker,
    )
