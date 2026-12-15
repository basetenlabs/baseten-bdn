"""Runs vLLM with its GPU worker dropped at pause and respawned at resume.

python start.py <the arguments of vllm serve>
"""

import contextlib
import os
import sys

import gpu_facts

from baseten.bdn import snapshot

# vLLM spawns the engine core and the worker, which run this file again as
# __mp_main__ and inherit what this sets. The worker starts inside
# mps_client(), so only the process started as __main__ leaves MPS.
if __name__ == "__main__":
    snapshot.leave_mps()
    os.environ[gpu_facts.FACTS_ENV] = gpu_facts.read()
# Every process imports vLLM without CUDA: only the worker may use it.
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
