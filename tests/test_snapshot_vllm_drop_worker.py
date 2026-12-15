from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from baseten.bdn import snapshot

DROP_WORKER_PATH = (
    Path(__file__).parent.parent / "examples" / "vllm_drop_worker" / "drop_worker.py"
)
VLLM_CONTEXT = "vLLM's context"
STANDBY_CONTEXT = "the standby's context"


class FakeProcess:
    """A worker process, which exits when it is shut down."""

    pid = 100

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


class FakeMultiprocExecutor:
    """The parts of vLLM's MultiprocExecutor that the example uses, recording
    its calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.workers: list[Any] = [SimpleNamespace(proc=FakeProcess())]
        self.shutting_down = False
        self.is_failed = False
        self.failure_callback: Any = "callback"
        # True fails every spawn; a number fails that many first ones.
        self.fail_spawn: bool | int = False

    def _init_executor(self) -> None:
        # vLLM looks get_mp_context up in the module at each call.
        executor_module = sys.modules["vllm.v1.executor.multiproc_executor"]
        self.calls.append(f"_init_executor through {executor_module.get_mp_context()}")
        if self.fail_spawn:
            if self.fail_spawn is not True:
                self.fail_spawn -= 1
            raise RuntimeError("spawn failed")
        self.workers = [SimpleNamespace(proc=FakeProcess())]
        # The real one resets the callback; the engine core registers it once.
        self.failure_callback = None

    def initialize_from_config(self, kv_cache_configs: Any) -> None:
        self.calls.append(f"initialize_from_config {kv_cache_configs}")

    def compile_or_warm_up_model(self) -> None:
        self.calls.append("compile_or_warm_up_model")

    def shutdown(self) -> None:
        # As vLLM's: it neither waits for the workers it kills nor touches
        # failure_callback.
        self.calls.append("shutdown")
        self.shutting_down = True


class FakeStandby:
    """A standby that started: workers forked from it come through its context."""

    pid = 555
    context = STANDBY_CONTEXT

    def __init__(self) -> None:
        self.stops = 0

    def running(self) -> bool:
        return self.stops == 0

    def stop(self) -> None:
        self.stops += 1


class FakeThread:
    def __init__(self, name: str, *, exits_when_joined: bool = True) -> None:
        self.name = name
        self.exits_when_joined = exits_when_joined
        self.joined: list[float | None] = []

    def join(self, timeout: float | None = None) -> None:
        self.joined.append(timeout)

    def is_alive(self) -> bool:
        return not (self.joined and self.exits_when_joined)


@pytest.fixture
def drop_worker(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The example's drop_worker module, over fakes of the vLLM modules it
    imports, as vLLM 0.28 and later lay them out."""
    for name in ("vllm", "vllm.v1", "vllm.v1.executor"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    logger_module = ModuleType("vllm.logger")
    logger_module.__dict__["init_logger"] = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)
    executor_module = ModuleType("vllm.v1.executor.multiproc_executor")
    executor_module.__dict__.update(
        MultiprocExecutor=FakeMultiprocExecutor,
        get_mp_context=lambda: VLLM_CONTEXT,
        get_file_store_init_method=lambda: "file:///tmp/vllm_dist",
    )
    monkeypatch.setitem(sys.modules, executor_module.__name__, executor_module)
    spec = importlib.util.spec_from_file_location("drop_worker", DROP_WORKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def standby(monkeypatch: pytest.MonkeyPatch) -> FakeStandby:
    """The standby the drop starts."""
    started = FakeStandby()
    monkeypatch.setattr(snapshot.Standby, "start", lambda preload, *, timeout: started)
    return started


def dropped_executor(drop_worker: Any, *, fail_spawn: bool | int) -> Any:
    executor = drop_worker.DropWorkerExecutor()
    executor.initialize_from_config("kv config")
    executor.collective_rpc(drop_worker.DROP_WORKER)
    executor.fail_spawn = fail_spawn
    executor.calls.clear()
    return executor


def monitor_threads(
    drop_worker: Any, monkeypatch: pytest.MonkeyPatch, *, exits_when_joined: bool
) -> tuple[FakeThread, FakeThread]:
    """vLLM's worker monitor thread of the failed respawn, and another thread."""
    monitor = FakeThread(
        drop_worker.MONITOR_THREAD_NAME, exits_when_joined=exits_when_joined
    )
    other = FakeThread("MainThread")
    monkeypatch.setattr(
        drop_worker, "threading", SimpleNamespace(enumerate=lambda: [other, monitor])
    )
    return monitor, other


def test_a_failed_respawn_through_the_standby_is_retried_the_way_vllm_does(
    drop_worker: Any,
    standby: FakeStandby,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monitor, other = monitor_threads(drop_worker, monkeypatch, exits_when_joined=True)
    executor = dropped_executor(drop_worker, fail_spawn=1)

    executor.collective_rpc(drop_worker.RESPAWN_WORKER)

    assert executor.calls == [
        f"_init_executor through {STANDBY_CONTEXT}",
        "shutdown",
        f"_init_executor through {VLLM_CONTEXT}",
        "initialize_from_config kv config",
        "compile_or_warm_up_model",
    ]
    assert monitor.joined == [drop_worker.MONITOR_EXIT_TIMEOUT_SEC]
    assert other.joined == []
    assert standby.stops == 1
    assert executor.standby is None
    assert drop_worker.multiproc_executor.get_mp_context() == VLLM_CONTEXT
    assert (executor.shutting_down, executor.is_failed) == (False, False)
    assert not executor.worker_dropped
    assert executor.failure_callback == "callback"
    assert "retrying without it: RuntimeError('spawn failed')" in caplog.text


def test_a_failed_retry_raises_and_keeps_the_worker_dropped(
    drop_worker: Any, standby: FakeStandby, monkeypatch: pytest.MonkeyPatch
) -> None:
    monitor_threads(drop_worker, monkeypatch, exits_when_joined=True)
    executor = dropped_executor(drop_worker, fail_spawn=True)

    with pytest.raises(RuntimeError, match="spawn failed"):
        executor.collective_rpc(drop_worker.RESPAWN_WORKER)

    assert executor.calls == [
        f"_init_executor through {STANDBY_CONTEXT}",
        "shutdown",
        f"_init_executor through {VLLM_CONTEXT}",
    ]
    assert drop_worker.multiproc_executor.get_mp_context() == VLLM_CONTEXT
    assert executor.worker_dropped


def test_no_retry_while_the_failed_respawns_monitor_thread_runs(
    drop_worker: Any, standby: FakeStandby, monkeypatch: pytest.MonkeyPatch
) -> None:
    monitor, _ = monitor_threads(drop_worker, monkeypatch, exits_when_joined=False)
    executor = dropped_executor(drop_worker, fail_spawn=1)

    with pytest.raises(RuntimeError, match="MultiprocWorkerMonitor still runs"):
        executor.collective_rpc(drop_worker.RESPAWN_WORKER)

    assert monitor.joined == [drop_worker.MONITOR_EXIT_TIMEOUT_SEC]
    assert executor.calls == [f"_init_executor through {STANDBY_CONTEXT}", "shutdown"]
    assert executor.worker_dropped


def test_a_failed_respawn_without_a_standby_is_not_retried(
    drop_worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_standby(preload: list[str], *, timeout: float) -> snapshot.Standby:
        raise snapshot.SnapshotError("the preload initialised CUDA")

    monkeypatch.setattr(snapshot.Standby, "start", no_standby)
    executor = dropped_executor(drop_worker, fail_spawn=1)

    with pytest.raises(RuntimeError, match="spawn failed"):
        executor.collective_rpc(drop_worker.RESPAWN_WORKER)

    assert executor.calls == [f"_init_executor through {VLLM_CONTEXT}"]
    assert executor.worker_dropped
