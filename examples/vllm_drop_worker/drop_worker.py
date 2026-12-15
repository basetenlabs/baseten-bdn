"""Drops vLLM's GPU worker at pause and starts it again at resume.

For vLLM on Baseten's MPS daemon, where the capture cannot hold a process that
is an MPS client. ``start.py`` runs vLLM with :class:`DropWorkerExecutor` in the
engine core and :class:`DropWorker` as the release:

* Pause stops the worker, so no process is an MPS client, then starts a
  :class:`~baseten.bdn.snapshot.Standby` that has imported what the worker
  imports. The capture keeps the standby.
* Resume starts the worker again, forked from the standby when it is still
  there, which skips the imports, then loads the weights and allocates the KV
  cache as at startup. Without the standby it starts the worker as vLLM does.

Tensor parallel size 1. Written against vLLM 0.26 to 0.29: ``MultiprocExecutor``
(``_init_executor``, ``initialize_from_config``, ``compile_or_warm_up_model``,
``shutdown``, ``workers``, ``failure_callback``, ``shutting_down``,
``is_failed``) and the module functions ``get_mp_context``, through which it
creates the worker process, and, before 0.28, ``get_distributed_init_method``.
"""

from __future__ import annotations

import contextlib
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from vllm.logger import init_logger
from vllm.v1.executor import multiproc_executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from baseten.bdn import snapshot
from baseten.bdn.snapshot.adapters import vllm

logger = init_logger(__name__)

EXECUTOR = "drop_worker.DropWorkerExecutor"
DROP_WORKER = "drop_worker"
RESPAWN_WORKER = "respawn_worker"
# What the standby imports; see worker_preload.py.
WORKER_PRELOAD = ["worker_preload"]
# What pause keeps for its reply to the supervisor once the worker is dropped.
PAUSE_REPLY_SEC = 5.0
# The least time worth giving a standby; with less left, resume starts the
# worker as vLLM does.
STANDBY_MIN_SEC = 5.0
# The standby's timeout outside a pause, where nothing bounds it.
STANDBY_DEFAULT_SEC = 30.0
WORKER_EXIT_TIMEOUT_SEC = 10
# vLLM's worker monitor thread (start_worker_monitor).
MONITOR_THREAD_NAME = "MultiprocWorkerMonitor"
MONITOR_EXIT_TIMEOUT_SEC = 5


class DropWorker(vllm.CustomRelease):
    """The release, in vLLM's API server: it asks the executor, in the engine
    core, to drop and respawn the worker."""

    def check(self, vllm_config: Any, args: Any) -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.distributed_executor_backend != EXECUTOR:
            raise snapshot.SnapshotError(
                f"run vLLM with --distributed-executor-backend {EXECUTOR}"
            )
        if parallel_config.world_size != 1:
            raise snapshot.SnapshotError(
                f"world size {parallel_config.world_size}: only a single worker "
                "can be dropped"
            )

    async def release(self, client: Any) -> None:
        seconds_left = snapshot.pause_time_left() - PAUSE_REPLY_SEC
        await client.collective_rpc(DROP_WORKER, args=(seconds_left,))

    async def restore(self, client: Any) -> None:
        await client.collective_rpc(RESPAWN_WORKER)


class DropWorkerExecutor(MultiprocExecutor):
    """vLLM's multiprocess executor, run even at tensor parallel size 1 so the
    worker is a process of its own, which can drop that process."""

    kv_cache_configs: Any = None
    worker_dropped = False
    standby: snapshot.Standby | None = None

    def _init_executor(self) -> None:
        # start.py called leave_mps(), so the worker is the only MPS client.
        with snapshot.mps_client(), _file_rendezvous():
            super()._init_executor()

    def initialize_from_config(self, kv_cache_configs: Any) -> Any:
        # Kept for the respawn, which must not profile the memory again.
        self.kv_cache_configs = kv_cache_configs
        return super().initialize_from_config(kv_cache_configs)

    def collective_rpc(self, method: Any, *args: Any, **kwargs: Any) -> Any:
        if method == DROP_WORKER:
            # EngineCore.collective_rpc passes (method, timeout, args, kwargs)
            # positionally (v0.26.0 vllm/v1/engine/core.py:952).
            rpc_args = (args[1] if len(args) > 1 else kwargs.get("args")) or ()
            return self.drop_worker(*rpc_args[:1])
        if method == RESPAWN_WORKER:
            return self.respawn_worker()
        if self.worker_dropped:
            raise RuntimeError(f"collective_rpc {method!r} while the worker is dropped")
        return super().collective_rpc(method, *args, **kwargs)

    def drop_worker(self, seconds_left: float | None = None) -> None:
        if self.worker_dropped:
            return
        deadline = None if seconds_left is None else time.monotonic() + seconds_left
        self.stop_workers()
        self.worker_dropped = True
        self.start_standby(deadline)

    def start_standby(self, deadline: float | None) -> None:
        """A standby that fails to start leaves the slow respawn; it never fails
        the pause."""
        timeout = STANDBY_DEFAULT_SEC
        if deadline is not None:
            timeout = deadline - time.monotonic()
        if timeout < STANDBY_MIN_SEC:
            logger.warning("%.1fs left in the pause: no standby", timeout)
            return
        try:
            self.standby = snapshot.Standby.start(WORKER_PRELOAD, timeout=timeout)
        except snapshot.SnapshotError as error:
            logger.warning(
                "no standby, so resume starts the worker as vLLM does: %s", error
            )

    def respawn_worker(self) -> None:
        if not self.worker_dropped:
            return
        failure_callback = self.failure_callback
        self.shutting_down = False
        self.is_failed = False
        failed_fork = None
        with self.worker_mp_context() as standby:
            try:
                self._init_executor()
            except Exception as error:
                if standby is None:
                    raise
                failed_fork = error
            else:
                if standby is not None:
                    self.warn_unless_forked_from(standby)
        if failed_fork is not None:
            self.discard_failed_fork(failed_fork)
            self._init_executor()
        self.failure_callback = failure_callback
        self.worker_dropped = False
        try:
            # Allocates the KV cache from the kept config and warms up. From
            # v0.27.0 the engine core warms up itself after
            # initialize_from_config; v0.26.0 does both in it.
            self.initialize_from_config(self.kv_cache_configs)
            warm_up = getattr(self, "compile_or_warm_up_model", None)
            if warm_up is not None:
                warm_up()
        except BaseException:
            self.worker_dropped = True
            raise

    @contextlib.contextmanager
    def worker_mp_context(self) -> Iterator[snapshot.Standby | None]:
        """Makes vLLM create the worker through the standby, and yields the
        standby it uses, or None. vLLM creates the worker through the module
        function get_mp_context, called in _init_executor and
        WorkerProc.make_worker_process."""
        standby = self.standby
        if standby is not None and not standby.running():
            logger.warning(
                "the standby is gone, so the worker starts as vLLM starts it"
            )
            standby.stop()
            standby = self.standby = None
        if standby is None:
            yield None
            return
        original = multiproc_executor.get_mp_context
        multiproc_executor.get_mp_context = lambda: standby.context
        try:
            yield standby
        finally:
            multiproc_executor.get_mp_context = original

    def warn_unless_forked_from(self, standby: snapshot.Standby) -> None:
        """If vLLM stops creating the worker through get_mp_context, the
        respawn quietly takes the slow way; the worker's parent shows it."""
        for worker in self.workers:
            if _parent_pid(worker.proc.pid) != standby.pid:
                logger.warning(
                    "worker pid=%d was not forked from the standby pid=%d",
                    worker.proc.pid,
                    standby.pid,
                )

    def discard_failed_fork(self, error: Exception) -> None:
        """Undoes a respawn through the standby that failed, so it can run again
        the way vLLM runs it."""
        logger.warning(
            "the worker forked from the standby failed, retrying without it: %r", error
        )
        self.stop_workers()
        # A monitor thread of the failed attempt would shut down the retry's worker.
        monitors = [t for t in threading.enumerate() if t.name == MONITOR_THREAD_NAME]
        for monitor in monitors:
            monitor.join(MONITOR_EXIT_TIMEOUT_SEC)
        if any(monitor.is_alive() for monitor in monitors):
            raise RuntimeError(
                f"{MONITOR_THREAD_NAME} still runs {MONITOR_EXIT_TIMEOUT_SEC}s after "
                "the failed respawn"
            ) from error
        if self.standby is not None:
            self.standby.stop()
            self.standby = None
        self.shutting_down = False
        self.is_failed = False

    def stop_workers(self) -> None:
        # shutdown() sets shutting_down, so the worker monitor does not report
        # the exit as a failure, and kills a worker still running after a few
        # seconds without waiting for it, so the wait is here.
        procs = [worker.proc for worker in self.workers]
        self.shutdown()
        self.workers = []
        for proc in procs:
            proc.join(WORKER_EXIT_TIMEOUT_SEC)
        alive = [proc.pid for proc in procs if proc.is_alive()]
        if alive:
            raise RuntimeError(
                f"worker processes {alive} still alive {WORKER_EXIT_TIMEOUT_SEC}s "
                "after shutdown"
            )


@contextlib.contextmanager
def _file_rendezvous() -> Iterator[None]:
    """Before 0.28 vLLM gives the worker tcp://127.0.0.1:<port>, a port it
    found free and closed; another process can take it before the worker binds
    it, and the worker fails with EADDRINUSE. Several engines respawning
    together in one container make that likely. 0.28 rendezvouses through a
    file instead (get_file_store_init_method); this does the same."""
    if hasattr(multiproc_executor, "get_file_store_init_method"):
        yield
        return
    original = multiproc_executor.get_distributed_init_method
    multiproc_executor.get_distributed_init_method = lambda ip, port: (
        f"file://{tempfile.gettempdir()}/vllm_dist_{uuid.uuid4().hex}"
    )
    try:
        yield
    finally:
        multiproc_executor.get_distributed_init_method = original


def _parent_pid(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as stat:
            # The command name, the second field, may hold spaces or ')'.
            return int(stat.read().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None
