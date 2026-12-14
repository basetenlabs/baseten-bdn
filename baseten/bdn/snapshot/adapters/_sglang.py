"""The SGLang adapter: a plugin that gates SGLang's HTTP server and serves the
snapshot hooks on its event loop.

SGLang 0.5.11 and later load it from the ``sglang.srt.plugins`` entry point
group. SGLang loads every installed plugin unless ``SGLANG_PLUGINS`` lists
them, so the plugin acts only in a server that ``serve()`` started. SGLang
logs and swallows an exception from a plugin, so every refusal is in a hook.
The plugin puts BEFORE hooks, whose exceptions reach the caller
(python/sglang/srt/plugins/hook_registry.py), on two functions:

* ``run_server`` in python/sglang/launch_server.py, which ``sglang serve``
  calls. It refuses the modes that run_server hands to a server other than
  the HTTP one, which the second hook never sees.
* ``launch_server`` in python/sglang/srt/entrypoints/http_server.py. It checks
  the server arguments, adds the admission gate to the module-level ``app``,
  records the event loop the app runs on, and passes a ``launch_callback``.
  SGLang calls the callback from its warmup thread once the warmup requests
  have gone through, or at once with --skip-server-warmup, and the callback
  starts the hook server on that loop.

Checked at v0.5.11 and v0.5.23. SGLang starts its scheduler and detokenizer
with spawn, so they load the plugin again, and it skips them.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import importlib
import multiprocessing
import os
import threading
from collections.abc import AsyncIterator, Callable
from typing import Any

from baseten.bdn.snapshot._hooks import AsyncHookServer
from baseten.bdn.snapshot._server import SnapshotError, logger
from baseten.bdn.snapshot.adapters._engine import (
    IDLE_POLL_SEC,
    RELEASE_ENV,
    RELEASES,
    EngineHooks,
    Tags,
    mark_engine,
    release_from_env,
    responses_of,
    step,
)
from baseten.bdn.snapshot.adapters._gate import AdmissionGate, GateMiddleware

PLUGIN_NAME = "baseten_bdn_snapshot"
RUN_SERVER = "sglang.launch_server.run_server"
LAUNCH_SERVER = "sglang.srt.entrypoints.http_server.launch_server"
# launch_server(server_args, init_tokenizer_manager_func, run_scheduler_process_func,
# run_detokenizer_process_func, execute_warmup_func, launch_callback): v0.5.11, v0.5.23.
LAUNCH_CALLBACK_POSITION = 5
# Bounds the warmup thread's wait for the server's event loop, and for the hook
# server to start listening on it.
START_TIMEOUT_SEC = 30.0
# Fields that make run_server start a server other than the HTTP one.
_OTHER_SERVERS = (
    ("encoder_only", "--encoder-only"),
    ("smg_grpc_mode", "--smg-grpc-mode"),
    ("grpc_mode", "--grpc-mode"),
    ("use_ray", "--use-ray"),
)
_NO_DRAFT_MODEL = ("NGRAM", "NONE")
# Quantizations whose checkpoints get_model_loader loads with a loader other
# than DefaultModelLoader, which update_weights_from_disk refuses (v1.0.0
# model_loader/loader.py, model_runner_components/weight_updater.py).
_OTHER_LOADER_QUANTIZATIONS = (
    "modelopt",
    "modelopt_fp8",
    "modelopt_fp4",
    "modelopt_mixed",
    "auto-round-int8",
)
_HOOKS = "baseten_bdn_snapshot_hooks"


class SglangEngine:
    """Drives SGLang's ``TokenizerManager``, which runs in the server process."""

    def __init__(
        self, manager: Any, gate: AdmissionGate, responses: Any = None
    ) -> None:
        self.manager = manager
        self.gate = gate
        self.responses = responses

    def model_location(self) -> str:
        return self.manager.model_path

    def in_flight(self) -> int:
        # The gate counts the requests it let through until their response
        # ends, and a background Responses generation outlives its response.
        # The manager's rid_to_state is not counted: /health runs a real
        # generate that sits there, and an aborted waiting request is never
        # removed from it (v0.5.11).
        background = (
            0 if self.responses is None else len(self.responses.background_tasks)
        )
        return self.gate.count + background

    async def stop_admissions(self) -> None:
        # Not pause_generation: /health runs a generate that would wait on it,
        # and none of its modes only stops new requests. release_memory pauses
        # the scheduler once the running requests have finished.
        self.gate.closed = True

    async def resume_admissions(self) -> None:
        self.gate.closed = False

    async def release_memory(self, tags: Tags) -> None:
        io_struct = importlib.import_module("sglang.srt.managers.io_struct")
        # The manager reads the scheduler's replies only once its handle loop
        # runs, which a request or the warmup starts. With --skip-server-warmup
        # and no request yet, nothing has.
        self.manager.auto_create_handle_loop()
        # The scheduler asserts it is idle when it releases, and pausing keeps
        # new requests out. Nothing runs after the idle wait, so abort drops
        # nothing.
        await step(
            "pause_generation",
            self.manager.pause_generation(
                io_struct.PauseGenerationReqInput(mode="abort")
            ),
        )
        await step("wait_scheduler_idle", self._wait_scheduler_idle())
        await step(
            "release_memory",
            self.manager.release_memory_occupation(
                io_struct.ReleaseMemoryOccupationReqInput(tags=list(tags))
            ),
        )

    async def _wait_scheduler_idle(self) -> None:
        # The scheduler can still hold a request whose response has ended: a
        # client that leaves a stream is aborted 2 s later, and an aborted
        # running request runs one more decode step. A release while it is
        # busy fails an assert that kills the server. flush_cache succeeds only
        # when the same check passes, and changes nothing when it fails
        # (v0.5.11 scheduler.py flush_cache). No bound of its own: the
        # supervisor's pause deadline ends a pause that never goes idle.
        while not (await self.manager.flush_cache()).success:
            await asyncio.sleep(IDLE_POLL_SEC)

    async def restore_memory(self, tags: Tags) -> None:
        io_struct = importlib.import_module("sglang.srt.managers.io_struct")
        # Both come back before the weight reload, which flushes the cache and
        # so touches the KV pool.
        for tag in tags:
            await step(
                f"wake_{tag}",
                self.manager.resume_memory_occupation(
                    io_struct.ResumeMemoryOccupationReqInput(tags=[tag])
                ),
            )
        if "weights" in tags:
            # SGLang does not back the weights up, so they come back empty.
            served_model_name = self.manager.served_model_name
            result = await step(
                "reload_weights",
                self.manager.update_weights_from_disk(
                    io_struct.UpdateWeightFromDiskReqInput(
                        model_path=self.manager.model_path
                    )
                ),
            )
            # The reload renames the served model to its path.
            self.manager.served_model_name = served_model_name
            # (success, message), with a third value in v0.5.11.
            success, message = result[0], result[1]
            if not success:
                raise SnapshotError(f"SGLang could not reload the weights: {message}")
        await step(
            "continue_generation",
            self.manager.continue_generation(io_struct.ContinueGenerationReqInput()),
        )


def plugin() -> None:
    """The ``sglang.srt.plugins`` entry point. It registers the hooks in a
    server that ``serve()`` started, and does nothing anywhere else."""
    if os.environ.get(RELEASE_ENV) is None:
        return
    # SGLang loads plugins again in its scheduler and detokenizer processes.
    if multiprocessing.parent_process() is not None:
        return
    hook_registry = importlib.import_module("sglang.srt.plugins.hook_registry")
    before = hook_registry.HookType.BEFORE
    hook_registry.HookRegistry.register(RUN_SERVER, before_run_server, before)
    hook_registry.HookRegistry.register(LAUNCH_SERVER, before_launch_server, before)


def before_run_server(*args: Any, **kwargs: Any) -> None:
    """BEFORE hook on ``run_server``: refuses the modes it would hand to a
    server the snapshot hooks never reach, before that server starts."""
    mark_engine("sglang")
    server_args = _server_args(args, kwargs)
    # The raw fields: run_server resolves them after this hook runs.
    for field, flag in _OTHER_SERVERS:
        if getattr(server_args, field, False):
            raise SnapshotError(
                f"{flag} is set: the snapshot hooks serve only SGLang's HTTP server"
            )


def before_launch_server(*args: Any, **kwargs: Any) -> tuple[tuple, dict[str, Any]]:
    """BEFORE hook on the HTTP server's ``launch_server``. A raise here stops
    the server before it starts."""
    http_server = importlib.import_module("sglang.srt.entrypoints.http_server")
    mark_engine("sglang")
    tags = release_from_env()
    if tags is None:
        raise SnapshotError(f"{RELEASE_ENV} is not set: start SGLang with serve()")
    server_args = _server_args(args, kwargs)
    if (
        kwargs.get("launch_callback") is not None
        or len(args) > LAUNCH_CALLBACK_POSITION
    ):
        raise SnapshotError(
            "launch_server already has a launch_callback, and the snapshot hooks "
            "do not chain another"
        )
    tags = checked_release(tags, config_of(server_args))
    # launch_server serves this module-level app, so the gate goes on first.
    gate = AdmissionGate()
    http_server.app.add_middleware(GateMiddleware, gate=gate)
    server_loop = record_server_loop(http_server.app)
    kwargs["launch_callback"] = launch_callback(tags, gate, server_loop)
    return args, kwargs


def _server_args(args: tuple, kwargs: dict[str, Any]) -> Any:
    server_args = args[0] if args else kwargs.get("server_args")
    if server_args is None:
        raise SnapshotError("SGLang started its server without server_args")
    return server_args


def config_of(server_args: Any) -> Any:
    """The server arguments as launch_server reads them. From v0.5.19
    run_server resolves them and launch_server reads the resolving view;
    before, the fields are plain attributes."""
    resolve_once = getattr(server_args, "resolve_once", None)
    if resolve_once is None:
        return server_args
    # run_server has resolved them already, so this returns at once.
    resolve_once()
    overrides = importlib.import_module("sglang.srt.arg_groups.overrides")
    return overrides.resolving_view(server_args)


def checked_release(tags: Tags, config: Any) -> Tags:
    """The release to serve, or SnapshotError for a server the hooks cannot
    serve."""
    if config.tokenizer_worker_num > 1:
        raise SnapshotError(
            f"--tokenizer-worker-num is {config.tokenizer_worker_num}: the "
            "snapshot hooks support one tokenizer worker"
        )
    if config.enable_http2:
        raise SnapshotError(
            "--enable-http2 is set: its server may not serve the app the "
            "admission gate is on"
        )
    envs = importlib.import_module("sglang.srt.environ").envs
    http_server = importlib.import_module("sglang.srt.entrypoints.http_server")
    # The native gRPC listener, from v0.5.16, serves requests past the app.
    # Before it, grpc_port is always set and nothing listens on it.
    grpc_env_port = getattr(envs, "SGLANG_GRPC_PORT", None)
    if hasattr(http_server, "_start_native_grpc_server_for_runtime") and (
        getattr(config, "grpc_port", None) is not None
        or (grpc_env_port is not None and grpc_env_port.get() is not None)
    ):
        raise SnapshotError(
            "--grpc-port is set: SGLang's gRPC listener serves requests the "
            "admission gate does not see"
        )
    # weight_cache_mode: from v0.5.17.
    weight_cache_mode = getattr(config, "weight_cache_mode", "off")
    if weight_cache_mode != "off":
        raise SnapshotError(
            f"--weight-cache-mode is {weight_cache_mode!r}: the snapshot hooks "
            "support only 'off'"
        )
    # SGLANG_RUST_SERVER: from v0.5.18. The Rust server inside the scheduler
    # serves requests instead of the app, and has no pause or memory routes.
    rust_server = getattr(envs, "SGLANG_RUST_SERVER", None)
    if rust_server is not None and rust_server.get():
        raise SnapshotError(
            "SGLANG_RUST_SERVER is set: the Rust server serves requests the "
            "admission gate does not see"
        )
    if not config.enable_memory_saver:
        raise SnapshotError(
            "SGLang runs without --enable-memory-saver, which pause needs to free "
            "GPU memory: add it to the server's arguments"
        )
    return _reloadable_release(tags, config)


def _reloadable_release(tags: Tags, config: Any) -> Tags:
    """kv_cache alone, with a warning, when the server arguments show that the
    reload could not bring the weights back. With --delete-ckpt-after-loading,
    SGLang deletes the checkpoint before it calls launch_callback (v0.5.11 and
    v1.0.0 http_server.py)."""
    if "weights" not in tags:
        return tags
    if _has_draft_model(config):
        return _kv_cache_only(
            "speculative decoding has a draft model that the reload would not "
            "bring back"
        )
    if config.delete_ckpt_after_loading:
        return _kv_cache_only(
            "--delete-ckpt-after-loading deletes the files the reload reads"
        )
    return tags


def _loadable_release(tags: Tags, model_config: Any) -> Tags:
    """kv_cache alone, with a warning, when the reload refuses the loader for
    the model's quantization. ``model_config`` has the quantization the
    checkpoint declares, which the server arguments need not name."""
    quantization = model_config.quantization
    if "weights" in tags and quantization in _OTHER_LOADER_QUANTIZATIONS:
        return _kv_cache_only(
            f"SGLang loads a {quantization} checkpoint with a loader the reload refuses"
        )
    return tags


def _kv_cache_only(reason: str) -> Tags:
    logger.warning(
        "release includes the weights, but %s; releasing only the KV cache, so "
        "the weights stay in memory and in the snapshot",
        reason,
    )
    return RELEASES["kv_cache"]


def _has_draft_model(config: Any) -> bool:
    """Every speculative algorithm but NGRAM runs a draft model."""
    algorithm = getattr(config, "speculative_algorithm", None)
    return algorithm is not None and str(algorithm).upper() not in _NO_DRAFT_MODEL


def record_server_loop(
    app: Any,
) -> concurrent.futures.Future[asyncio.AbstractEventLoop]:
    """Wraps the app's lifespan so it records the event loop it runs on.
    Starlette's router reads ``lifespan_context`` when the server starts."""
    server_loop: concurrent.futures.Future[asyncio.AbstractEventLoop] = (
        concurrent.futures.Future()
    )
    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(lifespan_app: Any) -> AsyncIterator[Any]:
        server_loop.set_result(asyncio.get_running_loop())
        async with inner(lifespan_app) as state:
            yield state

    app.router.lifespan_context = lifespan
    return server_loop


def launch_callback(
    tags: Tags,
    gate: AdmissionGate,
    server_loop: concurrent.futures.Future[asyncio.AbstractEventLoop],
) -> Callable[[], None]:
    def callback() -> None:
        try:
            start_hooks(tags, gate, server_loop)
        except Exception:  # noqa: BLE001 - any failure leaves no hooks
            # The server cannot be snapshotted, so it stops. /health may have
            # answered already.
            logger.exception("cannot serve the snapshot hooks, so SGLang stops")
            utils = importlib.import_module("sglang.srt.utils")
            utils.kill_process_tree(os.getpid())

    return callback


def start_hooks(
    tags: Tags,
    gate: AdmissionGate,
    server_loop: concurrent.futures.Future[asyncio.AbstractEventLoop],
) -> None:
    """Runs on SGLang's warmup thread, and starts the hook server on the
    server's event loop. The app's lifespan, which starts before that thread,
    sets ``server_loop``."""
    http_server = importlib.import_module("sglang.srt.entrypoints.http_server")
    manager = getattr(http_server.get_global_state(), "tokenizer_manager", None)
    if manager is None:
        raise SnapshotError("this SGLang process has no tokenizer manager")
    tags = _loadable_release(tags, manager.model_config)
    responses = responses_of(http_server.app.state)
    try:
        loop = server_loop.result(timeout=START_TIMEOUT_SEC)
    except TimeoutError:
        raise SnapshotError(
            "the server's event loop is not known: the app's lifespan did not run"
        ) from None
    handoff = _Handoff(loop)
    future = asyncio.run_coroutine_threadsafe(
        _serve_hooks(
            EngineHooks(SglangEngine(manager, gate, responses), tags), handoff
        ),
        loop,
    )
    try:
        server = future.result(timeout=START_TIMEOUT_SEC)
    except TimeoutError:
        # _serve_hooks has not started, and then does nothing, or it is
        # listening or about to, and then the handoff closes the server.
        # Cancelling it instead could stop it between listening and the
        # handoff, and leave the socket served.
        handoff.abandon()
        raise SnapshotError(
            f"the hook server did not start within {START_TIMEOUT_SEC:.0f}s"
        ) from None
    # Kept on the manager, so the hook server lives as long as the server.
    setattr(manager, _HOOKS, server)


class _Handoff:
    """Passes the hook server from the task that starts it to the warmup
    thread, or closes it when the warmup thread gave up first."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.lock = threading.Lock()
        self.abandoned = False
        self.server: AsyncHookServer | None = None

    def offer(self, server: AsyncHookServer) -> bool:
        """False when the warmup thread gave up, and the caller closes the
        server."""
        with self.lock:
            if self.abandoned:
                return False
            self.server = server
            return True

    def abandon(self) -> None:
        with self.lock:
            self.abandoned = True
            server = self.server
        if server is not None:
            # A hook server closes on its own loop.
            asyncio.run_coroutine_threadsafe(server.close(), self.loop)


async def _serve_hooks(hooks: EngineHooks, handoff: _Handoff) -> AsyncHookServer | None:
    if handoff.abandoned:
        return None
    server = AsyncHookServer(pause=hooks.pause, resume=hooks.resume)
    await server.start()
    if not handoff.offer(server):
        await server.close()
        return None
    return server
