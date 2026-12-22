from __future__ import annotations

import asyncio
import contextvars
import inspect
import os
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Self, TypeVar

from baseten.bdn.snapshot._server import (
    PAUSE,
    READY,
    RESUME,
    Listener,
    SnapshotError,
    listen,
    logger,
    run_phase,
    startup_target_from_env,
    wait_until_healthy,
)

SOCKET_ENV = "SNAPSHOT_SERVER_SOCKET"
# The supervisor's bound on one pause, which it reads from the same variable.
HOOK_TIMEOUT_ENV = "SNAPSHOT_HOOK_TIMEOUT_SECS"
DEFAULT_HOOK_TIMEOUT_SEC = 60
# The supervisor's bound on ready, which it reads from the same variable.
READY_TIMEOUT_ENV = "SNAPSHOT_READY_TIMEOUT_SECS"
DEFAULT_READY_TIMEOUT_SEC = 600

_pause_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "baseten_bdn_snapshot_pause_deadline", default=None
)

T = TypeVar("T")


def pause_time_left() -> float:
    """The seconds left before Baseten stops waiting for the pause in progress,
    negative once that time has passed.

    For a pause that does slow work and can do less of it, such as starting a
    helper process it can go without. Call it from ``pause`` or from anything
    ``pause`` awaits or runs in :class:`HookServer`'s worker thread; a thread
    that ``pause`` starts itself does not see it.

    Raises:
        SnapshotError: No pause is in progress here.
    """
    deadline = _pause_deadline.get()
    if deadline is None:
        raise SnapshotError("pause_time_left() is called outside a pause")
    return deadline - time.monotonic()


class AsyncHookServer:
    """Serves the snapshot hooks on the running event loop.

    For code on asyncio, such as a start script or an async server.
    ``pause`` and ``resume`` return awaitables, usually as ``async def``
    functions, and are awaited on the loop that called :meth:`start`. Use
    :class:`HookServer` for plain functions.

    ``pause`` runs once, before the container is captured. It stops GPU work
    and gets the model ready for the capture, such as by freeing GPU memory, in
    every process that uses the GPU, since the whole container is frozen
    together. ``resume`` runs after the capture, in the captured container and
    in every container restored from it. It undoes what ``pause`` did, redoes
    anything that must be fresh after a restore, such as secrets, connections
    and random seeds, and returns once the model can serve. A replica whose
    capture another replica took never pauses, and its resume is skipped.

    The capture waits until the model's health check passes. With
    ``hold_capture=True`` it also waits for :meth:`ready_for_capture`. A model
    that must not take requests before the capture waits for :meth:`serving`.

    Baseten bounds each step. The capture waits up to 10 minutes from the
    container's start; after that it is skipped and the model keeps serving.
    ``pause`` gets 60 seconds, and pause, the capture and ``resume`` together
    get 2 minutes. ``resume`` in a restored container gets 60 seconds. A hook
    that raises or runs over fails the snapshot: the container restarts and
    loads the model from scratch.

    Each engine process in a container runs one hook server. With several,
    such as one vLLM server per model, set ``SNAPSHOT_ENGINE_COUNT`` to their
    number. Where the container has no
    ``SNAPSHOT_SERVER_SOCKET``, as with GPU snapshots off or outside Baseten,
    :meth:`start` logs one line and serves nothing, so the same code runs
    everywhere.
    """

    def __init__(
        self,
        pause: Callable[[], Awaitable[object]],
        resume: Callable[[], Awaitable[object]],
        *,
        hold_capture: bool = False,
    ) -> None:
        _check_callable(pause=pause, resume=resume)
        self._hooks = _Hooks(
            pause=lambda: _await_hook("pause", pause),
            resume=lambda: _await_hook("resume", resume),
            hold_capture=hold_capture,
        )
        self._hold_capture = hold_capture
        self._started = False
        self._serving_deadline: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listener: Listener | None = None
        self._pid: int | None = None

    async def start(self) -> None:
        """Starts serving the hooks on the hook socket.

        Raises:
            SnapshotError: The server was already started, or another server
                serves the hook socket.
        """
        self._mark_started()
        socket_path = _socket_path_from_env()
        if socket_path is not None:
            await self._listen(socket_path)

    def ready_for_capture(self) -> None:
        """Lets the capture start, after ``hold_capture=True``.

        Call it once everything the snapshot should hold is loaded and warm,
        such as every worker process a start script launched. Until then the
        capture waits, up to the supervisor's ready deadline. Calling it again
        changes nothing, and it may be called from any thread.

        Raises:
            SnapshotError: The server was made without ``hold_capture=True``.
        """
        if not self._hold_capture:
            raise SnapshotError(
                "ready_for_capture() needs a hook server made with hold_capture=True"
            )
        if self._loop is None:
            self._hooks.allow_capture()
        else:
            self._loop.call_soon_threadsafe(self._hooks.allow_capture)

    async def serving(self) -> None:
        """Returns once this container may take requests.

        For a model that must not serve before the capture, such as one that
        joins a router's pool: make the server with ``hold_capture=True`` and
        start it before loading, call :meth:`ready_for_capture` once loaded,
        and join the pool when this returns. That is right away where the
        hooks are not served, and otherwise once Baseten resumes the
        container: after ``resume`` ran, in the captured container and in
        each one restored from it, or without a pause when another replica
        takes the capture. If the capture has not begun by the ready deadline
        (``SNAPSHOT_READY_TIMEOUT_SECS``, 600 seconds by default, counted here
        from :meth:`start`), Baseten no longer calls the hooks, so this
        returns then and refuses any later capture: a container that serves
        is never captured.

        Raises:
            SnapshotError: The server was not started, or a hook failed.
        """
        if not self._started:
            raise SnapshotError("serving() is called before start()")
        if self._serving_deadline is not None:
            await self._hooks.serving(self._serving_deadline)

    async def close(self) -> None:
        """Stops serving and removes the hook socket. Calling it again, or in a
        process forked after :meth:`start`, changes nothing."""
        listener, self._listener = self._listener, None
        if listener is not None and os.getpid() == self._pid:
            await listener.close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _mark_started(self) -> None:
        if self._started:
            raise SnapshotError("the hook server was already started")
        self._started = True

    async def _listen(self, socket_path: str) -> None:
        self._loop = asyncio.get_running_loop()
        self._pid = os.getpid()
        self._serving_deadline = time.monotonic() + _timeout_sec_from_env(
            READY_TIMEOUT_ENV, DEFAULT_READY_TIMEOUT_SEC
        )
        self._listener = await listen(socket_path, self._hooks.routes())
        logger.info("serving the snapshot hooks on %s", self._listener.socket_path)


class HookServer:
    """Serves the snapshot hooks from a thread of its own.

    For code that is not on asyncio, such as truss ``load()``. ``pause`` and
    ``resume`` are plain functions, run in a worker thread. The server thread
    runs its own event loop for the socket, and is frozen and restored with the
    rest of the process. Use :class:`AsyncHookServer` for ``async def``
    functions.

    ``pause`` and ``resume`` run as :class:`AsyncHookServer` describes, with
    the same time limits: pause once before the capture, resume after it and
    after each restore.

    Each engine process in a container runs one hook server. With several,
    such as one vLLM server per model, set ``SNAPSHOT_ENGINE_COUNT`` to their
    number. Where the container has no
    ``SNAPSHOT_SERVER_SOCKET``, as with GPU snapshots off or outside Baseten,
    :meth:`start` logs one line and serves nothing, so the same code runs
    everywhere.
    """

    def __init__(
        self,
        pause: Callable[[], object],
        resume: Callable[[], object],
        *,
        hold_capture: bool = False,
    ) -> None:
        _check_callable(pause=pause, resume=resume)
        for name, hook in (("pause", pause), ("resume", resume)):
            if inspect.iscoroutinefunction(hook):
                raise TypeError(
                    f"{name} is an async def function: HookServer runs plain "
                    "functions, and AsyncHookServer runs async ones"
                )
        self._server = AsyncHookServer(
            pause=lambda: asyncio.to_thread(_call_hook, "pause", pause),
            resume=lambda: asyncio.to_thread(_call_hook, "resume", resume),
            hold_capture=hold_capture,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._pid: int | None = None

    def start(self) -> None:
        """Starts serving the hooks on the hook socket, from a daemon thread.

        Raises:
            SnapshotError: The server was already started, or another server
                serves the hook socket.
        """
        self._server._mark_started()
        socket_path = _socket_path_from_env()
        if socket_path is None:
            return
        self._pid = os.getpid()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="baseten-bdn-snapshot", daemon=True
        )
        self._thread.start()
        try:
            self._call(self._server._listen(socket_path))
        except BaseException:
            self.close()
            raise

    def ready_for_capture(self) -> None:
        """Lets the capture start, after ``hold_capture=True``. See
        :meth:`AsyncHookServer.ready_for_capture`."""
        self._server.ready_for_capture()

    def close(self) -> None:
        """Stops serving, removes the hook socket and stops the server thread.
        Calling it again, or in a process forked after :meth:`start`, changes
        nothing."""
        loop, self._loop = self._loop, None
        # A forked child has no server thread; the socket is the parent's.
        if loop is None or self._thread is None or os.getpid() != self._pid:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._server.close(), loop).result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            self._thread.join()
            loop.close()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _call(self, coroutine: Coroutine[Any, Any, T]) -> T:
        if self._loop is None:
            raise SnapshotError("the hook server thread is not running")
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()


class _Hooks:
    """What the supervisor sees: ready, then at most one pause and one resume.

    It tracks its own state, so a repeated call changes nothing, and a hook
    that raised fails every later call: a hook is not safe to run twice, or
    after it failed halfway."""

    READY = "ready"
    PAUSED = "paused"
    SERVING = "serving"

    def __init__(
        self,
        pause: Callable[[], Awaitable[None]],
        resume: Callable[[], Awaitable[None]],
        hold_capture: bool,
    ) -> None:
        self._pause = pause
        self._resume = resume
        self._state = self.READY
        self._failed: str | None = None
        self._lock = asyncio.Lock()
        # Set once the container serves, or a hook failed.
        self._settled = asyncio.Event()
        self._ready_answered = False
        self._capture_closed = False
        self._capture_allowed = asyncio.Event()
        if not hold_capture:
            self._capture_allowed.set()
        self._startup_target = startup_target_from_env()

    def routes(self) -> dict[tuple[str, str], Callable[[], Awaitable[None]]]:
        return {READY: self.ready, PAUSE: self.pause, RESUME: self.resume}

    def allow_capture(self) -> None:
        self._capture_allowed.set()

    async def ready(self) -> None:
        await self._capture_allowed.wait()
        if self._startup_target is not None:
            await wait_until_healthy(self._startup_target)
        if self._capture_closed:
            raise SnapshotError(
                "the ready deadline passed, so the container serves without a capture"
            )
        self._ready_answered = True

    async def pause(self) -> None:
        async with self._lock:
            self._check_not_failed()
            if self._state == self.PAUSED:
                return
            if self._state == self.SERVING:
                raise SnapshotError("pause after resume: a container is captured once")
            token = _pause_deadline.set(
                time.monotonic()
                + _timeout_sec_from_env(HOOK_TIMEOUT_ENV, DEFAULT_HOOK_TIMEOUT_SEC)
            )
            try:
                await self._run("pause", self._pause)
            finally:
                _pause_deadline.reset(token)
            self._state = self.PAUSED

    async def resume(self) -> None:
        async with self._lock:
            self._check_not_failed()
            if self._state == self.SERVING:
                return
            if self._state == self.READY:
                # Another replica took the capture, so this one never paused.
                self._serve()
                return
            await self._run("resume", self._resume)
            self._serve()

    async def serving(self, deadline: float) -> None:
        try:
            await asyncio.wait_for(
                self._settled.wait(), max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            async with self._lock:
                # Once ready was answered, a pause or a resume follows.
                if self._state == self.READY and not self._ready_answered:
                    logger.warning(
                        "no capture began by the ready deadline; serving without one"
                    )
                    self._capture_closed = True
                    self._serve()
            await self._settled.wait()
        self._check_not_failed()

    def _serve(self) -> None:
        self._state = self.SERVING
        self._settled.set()

    def _check_not_failed(self) -> None:
        if self._failed is not None:
            raise SnapshotError(f"an earlier hook failed: {self._failed}")

    async def _run(self, name: str, hook: Callable[[], Awaitable[None]]) -> None:
        try:
            await run_phase(name, hook())
        except Exception as error:
            self._failed = f"{name} raised {error!r}"
            self._settled.set()
            raise


def _timeout_sec_from_env(name: str, default: int) -> int:
    """The supervisor refuses to start on a value that is not a number, so
    such a value never reaches a hook; the default stands in for it."""
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _socket_path_from_env() -> str | None:
    socket_path = os.environ.get(SOCKET_ENV)
    if not socket_path:
        logger.info(
            "%s is not set, so the snapshot hooks are not served and pause and "
            "resume will never be called",
            SOCKET_ENV,
        )
        return None
    if not os.path.isabs(socket_path):
        raise SnapshotError(
            f"{SOCKET_ENV} must be an absolute path, got {socket_path!r}"
        )
    return socket_path


def _check_callable(**hooks: object) -> None:
    for name, hook in hooks.items():
        if not callable(hook):
            raise TypeError(f"{name} must be callable, got {hook!r}")


async def _await_hook(name: str, hook: Callable[[], Awaitable[object]]) -> None:
    result = hook()
    if not inspect.isawaitable(result):
        raise SnapshotError(
            f"{name} returned {result!r}, not an awaitable: AsyncHookServer runs "
            "async functions, and HookServer runs plain ones"
        )
    await result


def _call_hook(name: str, hook: Callable[[], object]) -> None:
    result = hook()
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise SnapshotError(
            f"{name} returned an awaitable: HookServer runs plain functions, and "
            "AsyncHookServer runs async ones"
        )
