from __future__ import annotations

import contextlib
import multiprocessing
import multiprocessing.forkserver
import multiprocessing.util
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from baseten.bdn.snapshot._server import SnapshotError, logger

PROBE_MODULE = "baseten.bdn.snapshot._standby_probe"
# How long the probe child may take to exit before it is killed, within the
# start's timeout, and then to be reaped after SIGKILL, past it.
PROBE_EXIT_TIMEOUT_SEC = 5.0
NVIDIA_DEVICE_PREFIX = "/dev/nvidia"
_LINUX_ONLY = "a standby needs Linux"


class Standby:
    """A process with modules already imported, which new processes are forked
    from instead of starting a fresh interpreter.

    A server that drops its GPU process at pause, because the capture cannot
    hold it, starts one at the end of ``pause`` with what that process imports.
    The capture keeps it, so after a restore the GPU process is forked from it
    with its imports done. It is multiprocessing's forkserver with a preload
    list, and :meth:`start` refuses it if the imports initialised CUDA or
    opened a GPU device, since the capture cannot hold that either.

    A process runs one forkserver, so it has one standby. Linux only.
    """

    def __init__(self, context: StandbyContext, pid: int) -> None:
        self.context = context
        self.pid = pid

    @classmethod
    def start(cls, preload: Sequence[str], *, timeout: float) -> Standby:
        """Starts the standby, imports ``preload`` in it and checks that it
        holds no CUDA.

        Args:
            preload: The modules to import, in order. Set any environment
                variable they read before the call: the standby keeps this
                process's environment from that moment. On Python 3.11 the
                standby finds modules only on the interpreter's own path and
                ``PYTHONPATH``, not on paths added to ``sys.path`` since.
            timeout: Seconds for the imports and the check. In ``pause``, take
                it from :func:`~baseten.bdn.snapshot.pause_time_left`, less what
                ``pause`` still has to do.

        Raises:
            SnapshotError: The imports failed, ran past ``timeout``, initialised
                CUDA, opened a GPU device or left a child process running; the
                standby is stopped. Or another forkserver already runs in this
                process, which is left alone.
        """
        if sys.platform != "linux":
            raise SnapshotError(_LINUX_ONLY)
        server = _forkserver()
        if server._forkserver_pid is not None:
            raise SnapshotError(
                f"multiprocessing's forkserver already runs (pid "
                f"{server._forkserver_pid}), so this process cannot start a standby"
            )
        started = time.monotonic()
        modules = [*preload, PROBE_MODULE]
        context = StandbyContext()
        context.set_forkserver_preload(modules)
        try:
            state = _probe(context, modules, timeout)
            pid = state["forkserver_pid"]
            _check(pid, state)
        except BaseException:
            _stop_forkserver(server._forkserver_pid)
            raise
        logger.info("standby started pid=%d in %.1fs", pid, time.monotonic() - started)
        return cls(context, pid)

    def running(self) -> bool:
        """Whether the standby is still this process's forkserver and alive.
        Processes started through :attr:`context` after it stopped would come
        from a new forkserver without the imports or the check."""
        return _forkserver()._forkserver_pid == self.pid and not _exited(self.pid)

    def stop(self) -> None:
        """Kills the standby, unless it already stopped. multiprocessing sees
        the processes it started as exited from then on, so stop it only when
        none of them is in use."""
        _stop_forkserver(self.pid)


class StandbyContext:
    """multiprocessing's forkserver context, whose processes start with the
    environment of the process that starts them, as spawned ones do, instead
    of the standby's."""

    def __init__(self) -> None:
        self._context = multiprocessing.get_context("forkserver")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._context, name)

    def Process(
        self,
        group: None = None,
        target: Callable[..., object] | None = None,
        name: str | None = None,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        daemon: bool | None = None,
    ) -> multiprocessing.process.BaseProcess:
        if sys.platform != "linux":
            raise SnapshotError(_LINUX_ONLY)
        if target is None:
            return self._context.Process(
                group, None, name, args, kwargs or {}, daemon=daemon
            )
        return self._context.Process(
            group,
            _run_with_environment,
            name,
            (dict(os.environ), target, tuple(args), dict(kwargs or {})),
            daemon=daemon,
        )


def _run_with_environment(
    environment: dict[str, str],
    target: Callable[..., object],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> object:
    os.environ.clear()
    os.environ.update(environment)
    return target(*args, **kwargs)


def _report(connection: Any, modules: Sequence[str]) -> None:
    """Runs in a child of the standby and reports the standby's state, which
    the child inherited."""
    probe = sys.modules.get(PROBE_MODULE)
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    # torch.cuda.is_initialized() is false in any forked child, so the parent's
    # flags are read instead.
    in_bad_fork = getattr(cuda, "_is_in_bad_fork", lambda: False)
    connection.send(
        {
            "forkserver_pid": os.getppid(),
            "missing": [module for module in modules if module not in sys.modules],
            "cuda_initialized": bool(
                getattr(cuda, "_initialized", False)
                or in_bad_fork()
                or getattr(probe, "DRIVER_INITIALIZED", False)
            ),
        }
    )


def _probe(context: StandbyContext, modules: Sequence[str], timeout: float) -> dict:
    """Starts the forkserver through a probe child and returns what the child
    reports. Process.start() blocks until the forkserver has imported its
    preload, so a watchdog kills both when ``timeout`` passes."""
    if sys.platform != "linux":
        raise SnapshotError(_LINUX_ONLY)
    deadline = time.monotonic() + timeout
    server = _forkserver()
    timed_out = threading.Event()
    probe: multiprocessing.process.BaseProcess | None = None

    def kill() -> None:
        timed_out.set()
        # The probe reports its exit through the forkserver, so once the
        # forkserver is gone probe.kill() no longer reaches it: probe first.
        for pid in (getattr(probe, "pid", None), server._forkserver_pid):
            if pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)

    watchdog = threading.Timer(max(0.0, timeout), kill)
    watchdog.start()
    try:
        reader, writer = context.Pipe(duplex=False)
        try:
            probe = context._context.Process(
                target=_report, args=(writer, modules), daemon=True
            )
            probe.start()
            writer.close()
            if not reader.poll(max(0.0, deadline - time.monotonic())):
                timed_out.set()
                raise SnapshotError(f"the standby did not answer in {timeout:.1f}s")
            return reader.recv()
        finally:
            reader.close()
            if probe is not None and probe.pid is not None:
                probe.join(
                    min(PROBE_EXIT_TIMEOUT_SEC, max(0.0, deadline - time.monotonic()))
                )
                if probe.is_alive():
                    probe.kill()
                    # Reaped before _check counts the forkserver's children.
                    probe.join(PROBE_EXIT_TIMEOUT_SEC)
    except SnapshotError:
        raise
    except Exception as error:
        if timed_out.is_set():
            raise SnapshotError(
                f"the standby did not import its preload in {timeout:.1f}s"
            ) from error
        # The forkserver ignores only ImportError from its preload: any other
        # exception stops it, and the connection to it fails here.
        raise SnapshotError(f"the standby did not start: {error!r}") from error
    finally:
        watchdog.cancel()
        watchdog.join()


def _check(pid: int, state: dict) -> None:
    if state["missing"]:
        raise SnapshotError(f"the standby could not import {state['missing']}")
    nvidia_fds = _nvidia_fds(pid)
    children = _child_pids(pid)
    if state["cuda_initialized"] or nvidia_fds or children:
        raise SnapshotError(
            "the standby's imports left what the capture cannot hold: "
            f"cuda_initialized={state['cuda_initialized']} "
            f"gpu_device_files={nvidia_fds} child_processes={children}"
        )


def _nvidia_fds(pid: int) -> list[str]:
    found = []
    for name in os.listdir(f"/proc/{pid}/fd"):
        with contextlib.suppress(OSError):  # closed since the listing
            target = os.readlink(f"/proc/{pid}/fd/{name}")
            if target.startswith(NVIDIA_DEVICE_PREFIX):
                found.append(target)
    return found


def _child_pids(pid: int) -> list[int]:
    children = []
    for task in os.listdir(f"/proc/{pid}/task"):
        # A task that exited since the listing has no file to read.
        with (
            contextlib.suppress(OSError),
            open(f"/proc/{pid}/task/{task}/children") as listing,
        ):
            children.extend(int(child) for child in listing.read().split())
    return children


def _exited(pid: int) -> bool:
    """Whether the forkserver has exited, without reaping it, so that
    multiprocessing can still wait for it."""
    if sys.platform != "linux":
        raise SnapshotError(_LINUX_ONLY)
    try:
        return (
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        )
    except ChildProcessError:
        return True


def _stop_forkserver(pid: int | None) -> None:
    """Kills the forkserver and clears multiprocessing's record of it, when
    ``pid`` is still that forkserver. multiprocessing has no public stop."""
    server = _forkserver()
    if pid is None or server._forkserver_pid != pid:
        return
    if sys.platform != "linux":
        raise SnapshotError(_LINUX_ONLY)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    try:
        server._stop()
    except ChildProcessError:
        # Reaped elsewhere: _stop closed the alive fd before its waitpid
        # raised, so clear the rest of the record for the next start.
        address = server._forkserver_address
        server._forkserver_pid = None
        server._forkserver_address = None
        if hasattr(server, "_forkserver_authkey"):  # 3.14
            server._forkserver_authkey = None
        if address and not multiprocessing.util.is_abstract_socket_namespace(address):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(address)


def _forkserver() -> Any:
    """multiprocessing's forkserver record, which has no public interface."""
    return multiprocessing.forkserver._forkserver
