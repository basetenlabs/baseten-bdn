from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar, cast

from baseten.bdn.snapshot._server import (
    PAUSE,
    READY,
    RESUME,
    HookServer,
    SnapshotError,
    logger,
    run_phase,
    startup_target_from_env,
    wait_until_healthy,
)

SOCKET_ENV = "SNAPSHOT_SERVER_SOCKET"

T = TypeVar("T")
Hook = Callable[[], object]

_lock = threading.Lock()
_current: Registration | None = None


def register(pause: Hook, resume: Hook, *, hold_capture: bool = False) -> Registration:
    """Registers the functions that prepare the model for a GPU snapshot and
    pick it up again after.

    ``pause`` runs once, before the capture. It stops GPU work and gets the
    model ready for the capture, such as by freeing GPU memory, in every process
    that uses the GPU, since the whole replica is frozen together. ``resume``
    runs after the capture, in the captured container and in every container
    restored from it. It undoes what ``pause`` did, redoes anything that must be
    fresh after a restore, such as secrets, connections and random seeds, and
    returns once the model can serve. A replica whose capture another replica
    took never pauses, and its resume is skipped. A hook that raises is reported
    to Baseten as a failure, and every later pause or resume in the replica
    fails too, since a hook that stopped halfway may not be safe to run again.

    A plain function runs in a worker thread. An ``async def`` function runs on
    the event loop that called ``register()``, or on the SDK's own loop when
    ``register()`` was called outside one.

    The capture waits until the model's health check passes. With
    ``hold_capture=True`` it also waits for
    :meth:`Registration.ready_for_capture`.

    Call it once per replica, in the process that owns the engine. Where GPU
    snapshots are off, or outside Baseten, it logs one line and the hooks are
    never called, so the same code runs everywhere.

    Raises:
        SnapshotError: ``register()`` was already called in this process,
            or another process serves the hook socket.
    """
    global _current
    for name, hook in (("pause", pause), ("resume", resume)):
        if not callable(hook):
            raise TypeError(f"{name} must be callable, got {hook!r}")
    with _lock:
        if _current is not None:
            raise SnapshotError(
                "register() was already called in this process: a container has "
                "one registration, and its pause and resume cover every process"
            )
        socket_path = os.environ.get(SOCKET_ENV)
        hooks = None
        if not socket_path:
            logger.info(
                "GPU snapshots are off for this container, so pause and resume "
                "will never be called"
            )
        elif not os.path.isabs(socket_path):
            raise SnapshotError(
                f"{SOCKET_ENV} must be an absolute path, got {socket_path!r}"
            )
        else:
            hooks = _Hooks(pause, resume, _running_loop(), hold_capture)
            hooks.start(socket_path)
            logger.info("serving the snapshot hooks on %s", socket_path)
        _current = Registration(hooks, hold_capture)
        return _current


class Registration:
    """The handle :func:`register` returns."""

    def __init__(self, hooks: _Hooks | None, hold_capture: bool) -> None:
        self._hooks = hooks
        self._hold_capture = hold_capture

    def ready_for_capture(self) -> None:
        """Lets the capture start, after ``register(..., hold_capture=True)``.

        Call it once everything the snapshot should hold is loaded and warm,
        such as every worker process a start script launched. Until then the
        capture waits, up to the supervisor's ready deadline. Calling it again
        changes nothing.

        Raises:
            SnapshotError: ``register()`` was called without
                ``hold_capture=True``.
        """
        if not self._hold_capture:
            raise SnapshotError(
                "ready_for_capture() needs register(..., hold_capture=True)"
            )
        if self._hooks is not None:
            self._hooks.allow_capture()

    def _close(self) -> None:
        """Stops serving and forgets this registration, so a test can register
        again."""
        global _current
        with _lock:
            if self._hooks is not None:
                self._hooks.stop()
            if _current is self:
                _current = None


class _Hooks:
    """Serves the hooks from a daemon thread with its own event loop, so
    ``register()`` works from any thread, such as the one truss runs ``load()``
    in. The thread is frozen and restored with the rest of the process.

    It tracks its own state, so a repeated call changes nothing, and a hook that
    raised fails every later call: a hook is not safe to run twice, or after it
    failed halfway."""

    READY = "ready"
    PAUSED = "paused"
    SERVING = "serving"

    def __init__(
        self,
        pause: Hook,
        resume: Hook,
        hook_loop: asyncio.AbstractEventLoop | None,
        hold_capture: bool,
    ) -> None:
        self._pause_hook = pause
        self._resume_hook = resume
        # Where an async hook runs; None runs it on this object's own loop.
        self._hook_loop = hook_loop
        self._state = self.READY
        self._failed: str | None = None
        self._startup_target = startup_target_from_env()
        self._loop = asyncio.new_event_loop()
        self._lock = asyncio.Lock()
        self._capture_allowed = asyncio.Event()
        if not hold_capture:
            self._capture_allowed.set()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="baseten-bdn-snapshot", daemon=True
        )
        self._socket_path: str | None = None
        self._server: asyncio.Server | None = None

    def start(self, socket_path: str) -> None:
        self._thread.start()
        routes = {READY: self.ready, PAUSE: self.pause, RESUME: self.resume}
        try:
            self._server = self._call(HookServer(routes).start(socket_path))
        except BaseException:
            self.stop()
            raise
        self._socket_path = socket_path

    def stop(self) -> None:
        self._call(self._shutdown())
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()

    def allow_capture(self) -> None:
        self._loop.call_soon_threadsafe(self._capture_allowed.set)

    async def ready(self) -> None:
        await self._capture_allowed.wait()
        if self._startup_target is not None:
            await wait_until_healthy(self._startup_target)

    async def pause(self) -> None:
        async with self._lock:
            self._check_not_failed()
            if self._state == self.PAUSED:
                return
            if self._state == self.SERVING:
                raise SnapshotError("pause after resume: a container is captured once")
            await self._run("pause", self._pause_hook)
            self._state = self.PAUSED

    async def resume(self) -> None:
        async with self._lock:
            self._check_not_failed()
            if self._state == self.SERVING:
                return
            if self._state == self.READY:
                # Another replica took the capture, so this one never paused.
                self._state = self.SERVING
                return
            await self._run("resume", self._resume_hook)
            self._state = self.SERVING

    def _check_not_failed(self) -> None:
        if self._failed is not None:
            raise SnapshotError(f"an earlier hook failed: {self._failed}")

    async def _run(self, name: str, hook: Hook) -> None:
        try:
            await run_phase(name, self._invoke(hook))
        except Exception as error:
            self._failed = f"{name} raised {error!r}"
            raise

    async def _invoke(self, hook: Hook) -> None:
        if inspect.iscoroutinefunction(hook):
            coroutine = cast(Coroutine[Any, Any, object], hook())
            if self._hook_loop is None:
                await coroutine
            else:
                await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(coroutine, self._hook_loop)
                )
            return
        result = await asyncio.to_thread(hook)
        if inspect.isawaitable(result):
            if inspect.iscoroutine(result):
                result.close()
            raise SnapshotError(
                f"{hook!r} returned an awaitable: register an async def function, "
                "so the SDK runs it on the event loop that called register()"
            )

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
        current = asyncio.current_task()
        tasks = [task for task in asyncio.all_tasks() if task is not current]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._socket_path is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._socket_path)

    def _call(self, coroutine: Coroutine[Any, Any, T]) -> T:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
