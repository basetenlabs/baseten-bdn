"""The vLLM adapter: an endpoint plugin that gates the API server and serves
the snapshot hooks on its event loop.

From vLLM 0.26.0, vLLM loads it from the ``vllm.endpoint_plugins`` entry point
group when ``VLLM_PLUGINS`` names it, which ``serve()`` arranges. Before
0.26.0, ``serve()`` wraps the API server's ``build_app`` and
``init_app_state`` to call the same two methods.

The contract is vLLM v0.26.0: ``load_endpoint_plugins`` in
vllm/plugins/__init__.py, the ``EndpointPlugin`` interface in
vllm/plugins/endpoint_plugins/interface.py, and the awaited
``_init_endpoint_plugins_state`` in ``init_app_state`` in
vllm/entrypoints/openai/api_server.py. ``build_app``, which calls
``attach_router``, runs before ``serve_http`` starts the listener, so the
middleware can still be added, and ``init_state`` runs once the engine is up and
before the listener starts. Also checked at v0.32.0, where ``build_app`` is in
vllm/entrypoints/launchers/app.py and ``init_app_state`` in
vllm/entrypoints/launchers/api_server/app_state.py.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from baseten.bdn.snapshot._hooks import AsyncHookServer
from baseten.bdn.snapshot._server import SnapshotError, logger
from baseten.bdn.snapshot.adapters._engine import (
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
_GATE = "baseten_bdn_snapshot_gate"
_HOOKS = "baseten_bdn_snapshot_hooks"


class CustomRelease:
    """What pause frees and resume brings back, for a server the built-in
    releases do not fit, such as one that drops its GPU worker process.

    Pass the class itself as ``release`` to
    :func:`~baseten.bdn.snapshot.adapters.vllm.serve` or
    :func:`~baseten.bdn.snapshot.adapters.vllm.start`. vLLM's API server creates
    it with no arguments, so it must be importable from its module, and for
    ``start()`` that module cannot be ``__main__``.

    Pause still turns new requests away and waits for the running ones before
    :meth:`release`, and resume lets requests in again after :meth:`restore`.
    Before :meth:`release`, pause also clears vLLM's prefix, multimodal and
    encoder caches, as vLLM's sleep does, since they describe GPU memory a
    release may free.
    Both get vLLM's engine client, ``AsyncLLM``, whose ``collective_rpc``
    reaches the executor; a server can run its own executor with
    ``--distributed-executor-backend``.
    """

    def check(self, vllm_config: Any, args: Any) -> None:
        """Raises SnapshotError for a server this release cannot pause. Runs
        once the engine is up and before the server listens, so a refusal stops
        it. Checks nothing by default."""

    async def release(self, client: Any) -> None:
        """Frees GPU memory, so the capture leaves it out."""
        raise NotImplementedError

    async def restore(self, client: Any) -> None:
        """Brings back what :meth:`release` freed."""
        raise NotImplementedError


def custom_release_path(release: type[CustomRelease]) -> str:
    """``module:qualname``, how serve() passes the class to vLLM's API server,
    which imports it from that path."""
    if not (isinstance(release, type) and issubclass(release, CustomRelease)):
        raise TypeError(
            f"release must be one of {sorted(RELEASES)} or a CustomRelease "
            f"subclass, got {release!r}"
        )
    path = f"{release.__module__}:{release.__qualname__}"
    refusal = (
        f"vLLM's API server imports the release class as {path}, which does not "
        f"give back {release!r}: define it at the top level of a module, under "
        "its own name"
    )
    try:
        imported = load_custom_release(path)
    except (ImportError, AttributeError, SnapshotError) as error:
        raise TypeError(refusal) from error
    if imported is not release:
        raise TypeError(refusal)
    return path


def load_custom_release(path: str) -> type[CustomRelease]:
    module_name, _, qualname = path.partition(":")
    found: Any = importlib.import_module(module_name)
    for name in qualname.split("."):
        found = getattr(found, name)
    if not (isinstance(found, type) and issubclass(found, CustomRelease)):
        raise SnapshotError(f"{path} is not a CustomRelease subclass")
    return found


def _release_from_env() -> Tags | type[CustomRelease] | None:
    value = os.environ.get(RELEASE_ENV)
    if value is not None and ":" in value:
        return load_custom_release(value)
    return release_from_env()


class VllmEngine:
    """Drives vLLM's in-process engine client, ``AsyncLLM``."""

    def __init__(
        self,
        client: Any,
        gate: AdmissionGate,
        responses: Any = None,
        custom: CustomRelease | None = None,
    ) -> None:
        self.client = client
        self.gate = gate
        self.responses = responses
        self.custom = custom
        # AsyncLLM.release_kv_cache_memory first appears in v0.31.0.
        self.discards_kv_cache = hasattr(client, "release_kv_cache_memory")

    def model_location(self) -> str:
        return self.client.vllm_config.model_config.model

    def in_flight(self) -> int:
        # A request the gate let through may not have reached the engine yet,
        # and one that reached it is in both counts. A background Responses
        # generation outlives its response and leaves the engine between turns
        # (v0.26.0 vllm/entrypoints/openai/responses/serving.py:578-580), so its
        # task is added.
        background = (
            0 if self.responses is None else len(self.responses.background_tasks)
        )
        return max(self.gate.count, _unfinished_requests(self.client)) + background

    async def stop_admissions(self) -> None:
        # pause_generation(mode="wait") lets running requests finish but has
        # no bound, and it queues new requests instead of refusing them.
        self.gate.closed = True

    async def resume_admissions(self) -> None:
        self.gate.closed = False

    async def release_memory(self, tags: Tags) -> None:
        if self.custom is not None:
            await self.clear_caches()
            await step("release", self.custom.release(self.client))
            return
        # The executor returns from sleep without sleeping when it already
        # sleeps (v0.26.0 vllm/v1/executor/abstract.py:318-321), and resume
        # would then wake an engine it did not put to sleep. is_sleeping is
        # also true while the scheduler is paused.
        if await self.client.is_sleeping():
            raise SnapshotError(
                "the vLLM engine is already sleeping or paused: let only the "
                "snapshot hooks put it to sleep"
            )
        # mode="wait" lets running requests finish, where the default aborts
        # them; none are running after the idle wait.
        if "weights" in tags:
            # Level 2 drops the weights and the KV cache.
            await step("sleep", self.client.sleep(level=2, mode="wait"))
        elif self.discards_kv_cache:
            # The weights stay on the GPU, so the capture holds them. Level 1
            # would copy them to pinned host memory inside the pause, and the
            # capture would write that copy too.
            await step("pause_generation", self.client.pause_generation(mode="wait"))
            await step("release_kv_cache", self.client.release_kv_cache_memory())
        else:
            # Before v0.31.0 level 1 is the only way to drop the KV cache.
            await step("sleep", self.client.sleep(level=1, mode="wait"))

    async def clear_caches(self) -> None:
        """Clears what the engine core keeps about the KV cache and the
        encoder outputs, which a custom release may free: a prefix-cache hit
        after resume would otherwise read KV blocks nothing wrote. vLLM's sleep
        clears the same caches (v0.26.0 vllm/v1/engine/core.py:847)."""
        # False when requests still run (v0.26.0 vllm/v1/engine/async_llm.py:921).
        if not await step("reset_prefix_cache", self.client.reset_prefix_cache()):
            raise SnapshotError("vLLM did not reset its prefix cache")
        await step("reset_mm_cache", self.client.reset_mm_cache())
        await step("reset_encoder_cache", self.client.reset_encoder_cache())

    async def restore_memory(self, tags: Tags) -> None:
        if self.custom is not None:
            await step("restore", self.custom.restore(self.client))
            return
        if "weights" in tags or not self.discards_kv_cache:
            await step("wake_weights", self.client.wake_up(tags=["weights"]))
        if "weights" in tags:
            # Level 2 left the weights unfilled: reload them from the model's files.
            await step("reload_weights", self.client.collective_rpc("reload_weights"))
        # Waking the last sleeping tag also resumes the scheduler (v0.31.0
        # vllm/v1/engine/core.py:957-978), including after pause_generation.
        await step("wake_kv_cache", self.client.wake_up(tags=["kv_cache"]))


def _unfinished_requests(client: Any) -> int:
    """The requests the client has accepted and not finished. v0.29 has
    ``get_num_unfinished_requests`` on AsyncLLM; v0.26 has the same count only
    on its ``output_processor``."""
    count = getattr(client, "get_num_unfinished_requests", None)
    if count is None:
        count = getattr(
            getattr(client, "output_processor", None),
            "get_num_unfinished_requests",
            None,
        )
    if count is None:
        raise SnapshotError("this vLLM client cannot count its running requests")
    return count()


def _has_drafter(vllm_config: Any) -> bool:
    """Whether speculative decoding runs a draft model. ngram sets the draft
    config to the target's and suffix leaves it None, so neither has one."""
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return False
    draft = getattr(speculative_config, "draft_model_config", None)
    return draft is not None and draft is not speculative_config.target_model_config


def _has_st_projector(model_config: Any) -> bool:
    """Whether a pooling model has Sentence-Transformers Dense layers. vLLM
    loads them with the pooler from their own files, which
    ``reload_weights`` does not read (v0.35.0
    vllm/model_executor/models/adapters.py, ``_load_st_projector``)."""
    if model_config.runner_type != "pooling":
        return False
    config = importlib.import_module("vllm.transformers_utils.config")
    dense_modules = config.try_get_dense_modules(
        model_config.model, revision=model_config.revision
    )
    return dense_modules is not None


def _reloadable_release(tags: Tags, vllm_config: Any) -> Tags:
    """kv_cache alone, with a warning, when the weights include parameters
    that ``reload_weights`` would not bring back, so they would come back
    empty with no error.

    A draft model: level 2 discards the drafter's parameters and
    ``reload_weights`` restores only the target (v0.35.0
    vllm/v1/worker/gpu_worker.py, ``_discardable_parameters``), so acceptance
    drops to 0. ``--sleep-preserve-parameter-names 'draft.*'`` keeps them from
    v0.32.0, but the output after such a reload has not been checked to match,
    so the weights stay. Sentence-Transformers Dense layers: the embeddings
    come back NaN."""
    if "weights" not in tags:
        return tags
    if _has_drafter(vllm_config):
        kept = "speculative decoding has a draft model"
    elif _has_st_projector(vllm_config.model_config):
        kept = "the model has Sentence-Transformers Dense layers"
    else:
        return tags
    logger.warning(
        "release includes the weights, but %s that the reload would not bring "
        "back; releasing only the KV cache, so the weights stay in memory and in "
        "the snapshot",
        kept,
    )
    return RELEASES["kv_cache"]


def check_launch(args: Any) -> None:
    """SnapshotError for a launch that runs no Python API server in this
    process. ``vllm serve`` sends these elsewhere before it builds the app
    (v0.35.0 vllm/entrypoints/cli/serve.py, ``ServeSubcommand.cmd``), so the
    plugin never attaches and the server would run without the admission gate
    or the hooks."""
    # Before any refusal, so a refused server still names its engine.
    mark_engine("vllm")
    if getattr(args, "grpc", False):
        raise SnapshotError(
            "--grpc is set: vLLM's gRPC server serves requests without the "
            "admission gate or the snapshot hooks"
        )
    if getattr(args, "headless", False) or getattr(args, "api_server_count", None) == 0:
        raise SnapshotError(
            "--headless or --api-server-count 0 is set: vLLM runs no API server "
            "for the snapshot hooks"
        )
    envs = importlib.import_module("vllm.envs")
    if getattr(envs, "VLLM_USE_RUST_FRONTEND", False):
        raise SnapshotError(
            "VLLM_USE_RUST_FRONTEND is set: vLLM's Rust front end serves requests "
            "without the admission gate or the snapshot hooks"
        )


def _check_one_engine(args: Any) -> None:
    """SnapshotError for a server with more than one API server or engine,
    whatever the release."""
    api_server_count = getattr(args, "api_server_count", None) or 1
    if api_server_count > 1:
        raise SnapshotError(
            f"--api-server-count is {api_server_count}: the snapshot hooks support "
            "one API server"
        )
    data_parallel_size = getattr(args, "data_parallel_size", None) or 1
    if data_parallel_size > 1:
        raise SnapshotError(
            f"--data-parallel-size is {data_parallel_size}: the snapshot hooks "
            "support one engine"
        )


def _checked_release(tags: Tags, vllm_config: Any, args: Any) -> Tags:
    """The built-in release to serve, or SnapshotError for a server the hooks
    cannot serve, which stops it before it listens."""
    _check_one_engine(args)
    if not vllm_config.model_config.enable_sleep_mode:
        raise SnapshotError(
            "vLLM runs without --enable-sleep-mode, which pause needs to free GPU "
            "memory: add it to the server's arguments"
        )
    # sleep(mode="wait") raises in the in-process engine (v0.26.0
    # vllm/v1/engine/core.py:839).
    if int(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1")) == 0:
        raise SnapshotError(
            "VLLM_ENABLE_V1_MULTIPROCESSING is 0, and vLLM's in-process engine "
            "cannot sleep"
        )
    return _reloadable_release(tags, vllm_config)


class EndpointPlugin:
    """Adds no routes. It gates inference requests and serves the hooks.

    It does nothing in a server that ``serve()`` did not start."""

    name = PLUGIN_NAME
    required_tasks = None

    def __init__(self, release: Tags | type[CustomRelease] | None) -> None:
        self.release = release

    def attach_router(self, app: Any) -> None:
        if self.release is None:
            return
        gate = AdmissionGate()
        setattr(app.state, _GATE, gate)
        app.add_middleware(GateMiddleware, gate=gate)

    async def init_state(self, engine_client: Any, state: Any, args: Any) -> None:
        # The CPU-only render server has no engine to snapshot.
        if self.release is None or engine_client is None:
            return
        # Before any refusal, so a refused server still names its engine.
        mark_engine("vllm")
        # A raise here propagates out of vLLM's init_app_state and stops the
        # server before it listens.
        custom = None
        if isinstance(self.release, type):
            _check_one_engine(args)
            custom = self.release()
            custom.check(engine_client.vllm_config, args)
            tags: Tags = ()
        else:
            tags = _checked_release(self.release, engine_client.vllm_config, args)
        engine = VllmEngine(
            engine_client, getattr(state, _GATE), responses_of(state), custom
        )
        hooks = EngineHooks(engine, tags)
        server = AsyncHookServer(pause=hooks.pause, resume=hooks.resume)
        await server.start()
        # On the app state, so the server lives as long as the app.
        setattr(state, _HOOKS, server)


def plugin() -> EndpointPlugin:
    """The ``vllm.endpoint_plugins`` entry point."""
    return EndpointPlugin(_release_from_env())
