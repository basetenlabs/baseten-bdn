"""What the standby imports: what vLLM's GPU worker imports before it uses the
GPU. Nothing here may initialise CUDA or open a GPU device, since the capture
cannot hold either; the standby refuses itself if something did, and the worker
then starts as vLLM starts it.
"""

import os
import time

# torch.cuda.is_available() and device_count(), which vLLM's imports call, run
# cuInit unless this is set, and count GPUs through NVML when it is. Only the
# standby has it: the worker gets the engine core's environment back.
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import gpu_facts

# How long imports may leave child processes running, such as background
# compiles; the standby must have none.
CHILDREN_EXIT_TIMEOUT_SEC = 30


def _children() -> list[str]:
    found = []
    for task in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{task}/children") as children:
                found.extend(children.read().split())
        except OSError:
            continue
    return found


def _release_nvml() -> None:
    """Balances an NVML init an import left open, which holds /dev/nvidiactl.
    vLLM initialises NVML through its own copy of pynvml when it has one."""
    try:
        from vllm.utils.import_utils import import_pynvml

        pynvml = import_pynvml()
    except ImportError:
        return
    for _ in range(8):
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            return


with gpu_facts.answering(os.environ[gpu_facts.FACTS_ENV]):
    # In the order the worker imports them: the platform, whose resolution runs
    # vLLM's triton driver probe, then the worker's entry point
    # (WorkerProc.worker_main) and the CUDA worker class.
    # isort: off
    from vllm.platforms import current_platform  # noqa: F401
    import vllm.config
    import vllm.v1.executor.multiproc_executor
    import vllm.v1.worker.gpu_worker  # noqa: F401
    # isort: on

_release_nvml()
_deadline = time.monotonic() + CHILDREN_EXIT_TIMEOUT_SEC
while _children() and time.monotonic() < _deadline:
    time.sleep(0.5)
