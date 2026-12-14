from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import logging
import os
import runpy
import sys
import threading
import warnings
from collections.abc import AsyncIterator, Iterator
from importlib.metadata import entry_points
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from baseten.bdn.snapshot import SnapshotError
from baseten.bdn.snapshot.adapters import _engine, _launch, _sglang
from baseten.bdn.snapshot.adapters import sglang as sglang_adapter
from baseten.bdn.snapshot.adapters._engine import RELEASE_ENV, EngineHooks
from baseten.bdn.snapshot.adapters._gate import AdmissionGate, GateMiddleware
from baseten.bdn.snapshot.adapters._sglang import (
    LAUNCH_SERVER,
    PLUGIN_NAME,
    RUN_SERVER,
    SglangEngine,
)
from tests.test_snapshot import call
from tests.test_snapshot_vllm import engine_marker

KV = ("kv_cache",)
WEIGHTS_AND_KV = ("weights", "kv_cache")
SERVE_ARGS = ["--model-path", "/models/qwen", "--enable-memory-saver"]


class FakeManager:
    """The TokenizerManager calls the adapter makes, recorded in order.
    ``busy_flushes`` is how many flush_cache calls find the scheduler busy."""

    def __init__(
        self, *, busy_flushes: int = 0, reload_result: Any = (True, "")
    ) -> None:
        self.calls: list[str] = []
        self.model_path = "/models/qwen"
        self.served_model_name = "qwen"
        self.model_config = SimpleNamespace(quantization=None)
        self.busy_flushes = busy_flushes
        self.reload_result = reload_result

    def auto_create_handle_loop(self) -> None:
        self.calls.append("auto_create_handle_loop")

    async def pause_generation(self, obj: Any) -> None:
        self.calls.append(f"pause_generation mode={obj.mode}")

    async def flush_cache(self) -> SimpleNamespace:
        self.calls.append("flush_cache")
        if self.busy_flushes:
            self.busy_flushes -= 1
            return SimpleNamespace(success=False)
        return SimpleNamespace(success=True)

    async def release_memory_occupation(self, obj: Any) -> None:
        self.calls.append(f"release {obj.tags}")

    async def resume_memory_occupation(self, obj: Any) -> None:
        self.calls.append(f"resume {obj.tags}")

    async def update_weights_from_disk(self, obj: Any) -> Any:
        self.calls.append(f"update_weights_from_disk {obj.model_path}")
        # As SGLang does: the reload renames the served model to its path.
        self.served_model_name = obj.model_path
        return self.reload_result

    async def continue_generation(self, obj: Any) -> None:
        self.calls.append("continue_generation")


@contextlib.asynccontextmanager
async def sglang_lifespan(app: Any) -> AsyncIterator[None]:
    yield


class FakeApp:
    """What the hooks use of the FastAPI app in SGLang's http_server."""

    def __init__(self) -> None:
        self.state = SimpleNamespace()
        self.middleware: list[tuple[type, dict[str, Any]]] = []
        self.router = SimpleNamespace(lifespan_context=sglang_lifespan)

    def add_middleware(self, middleware_class: type, **options: Any) -> None:
        self.middleware.append((middleware_class, options))


class Env:
    def __init__(self, value: Any) -> None:
        self.value = value

    def get(self) -> Any:
        return self.value


def request_type(name: str) -> type:
    return type(name, (SimpleNamespace,), {})


@pytest.fixture
def fake_sglang(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Puts the SGLang modules the adapter imports into sys.modules."""
    monkeypatch.delenv(RELEASE_ENV, raising=False)
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    fake = SimpleNamespace(
        app=FakeApp(),
        state=SimpleNamespace(tokenizer_manager=FakeManager()),
        registered=[],
        killed=[],
        ran=[],
        envs=SimpleNamespace(SGLANG_GRPC_PORT=Env(None), SGLANG_RUST_SERVER=Env(False)),
    )

    def module(name: str, **attributes: Any) -> None:
        mod = ModuleType(name)
        mod.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, mod)

    for package in (
        "sglang",
        "sglang.cli",
        "sglang.srt",
        "sglang.srt.managers",
        "sglang.srt.entrypoints",
        "sglang.srt.plugins",
        "sglang.srt.arg_groups",
    ):
        module(package)
    module(
        "sglang.srt.managers.io_struct",
        **{
            name: request_type(name)
            for name in (
                "PauseGenerationReqInput",
                "ContinueGenerationReqInput",
                "ReleaseMemoryOccupationReqInput",
                "ResumeMemoryOccupationReqInput",
                "UpdateWeightFromDiskReqInput",
            )
        },
    )
    module(
        "sglang.srt.entrypoints.http_server",
        app=fake.app,
        get_global_state=lambda: fake.state,
        _start_native_grpc_server_for_runtime=lambda **kwargs: None,
    )
    module(
        "sglang.srt.plugins.hook_registry",
        HookType=SimpleNamespace(BEFORE="before"),
        HookRegistry=SimpleNamespace(
            register=lambda target, hook, hook_type: fake.registered.append(
                (target, hook, hook_type)
            )
        ),
    )
    module("sglang.srt.environ", envs=fake.envs)
    module("sglang.srt.utils", kill_process_tree=fake.killed.append)
    module(
        "sglang.srt.arg_groups.overrides",
        resolving_view=lambda server_args: server_args.view,
    )
    module(
        "sglang.cli.main",
        main=lambda: fake.ran.append((list(sys.argv), os.environ.get(RELEASE_ENV))),
    )
    return fake


def server_args(**overrides: Any) -> SimpleNamespace:
    """The fields the hooks read, as SGLang's ServerArgs has them at v0.5.23,
    with the defaults of `sglang serve --enable-memory-saver`."""
    fields: dict[str, Any] = {
        "model_path": "/models/qwen",
        "enable_memory_saver": True,
        "tokenizer_worker_num": 1,
        "enable_http2": False,
        "grpc_port": None,
        "smg_grpc_mode": False,
        "grpc_mode": False,
        "encoder_only": False,
        "use_ray": False,
        "weight_cache_mode": "off",
        "speculative_algorithm": None,
        "delete_ckpt_after_loading": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_engine, "IDLE_POLL_SEC", 0.01)
    monkeypatch.setattr(_sglang, "IDLE_POLL_SEC", 0.01)


PAUSE_KV = [
    "auto_create_handle_loop",
    "pause_generation mode=abort",
    "flush_cache",
    "release ['kv_cache']",
]
PAUSE_WEIGHTS = [*PAUSE_KV[:3], "release ['weights', 'kv_cache']"]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (KV, [*PAUSE_KV, "resume ['kv_cache']", "continue_generation"]),
        (
            WEIGHTS_AND_KV,
            [
                *PAUSE_WEIGHTS,
                "resume ['weights']",
                "resume ['kv_cache']",
                "update_weights_from_disk /models/qwen",
                "continue_generation",
            ],
        ),
    ],
)
async def test_pause_and_resume_call_sglang_in_order(
    fake_sglang: SimpleNamespace, tags: tuple[str, ...], expected: list[str]
) -> None:
    manager = FakeManager()
    hooks = EngineHooks(SglangEngine(manager, AdmissionGate()), tags)

    await hooks.pause()
    await hooks.resume()

    assert manager.calls == expected


async def test_resume_keeps_the_served_model_name(fake_sglang: SimpleNamespace) -> None:
    manager = FakeManager()
    hooks = EngineHooks(SglangEngine(manager, AdmissionGate()), WEIGHTS_AND_KV)

    await hooks.pause()
    await hooks.resume()

    assert manager.served_model_name == "qwen"


async def test_a_failed_reload_fails_resume_before_generation_continues(
    fake_sglang: SimpleNamespace,
) -> None:
    manager = FakeManager(reload_result=(False, "no such file"))
    engine = SglangEngine(manager, AdmissionGate())

    with pytest.raises(SnapshotError, match="no such file"):
        await engine.restore_memory(WEIGHTS_AND_KV)

    assert "continue_generation" not in manager.calls


async def test_resume_reads_the_three_value_reload_result_of_v0_5_11(
    fake_sglang: SimpleNamespace,
) -> None:
    manager = FakeManager(reload_result=(True, "", 0))

    await SglangEngine(manager, AdmissionGate()).restore_memory(WEIGHTS_AND_KV)

    assert manager.calls[-1] == "continue_generation"


@pytest.mark.usefixtures("fast_polls")
async def test_release_waits_for_the_scheduler_to_go_idle(
    fake_sglang: SimpleNamespace,
) -> None:
    manager = FakeManager(busy_flushes=2)

    await SglangEngine(manager, AdmissionGate()).release_memory(KV)

    assert manager.calls == [
        "auto_create_handle_loop",
        "pause_generation mode=abort",
        "flush_cache",
        "flush_cache",
        "flush_cache",
        "release ['kv_cache']",
    ]


@pytest.mark.usefixtures("fast_polls")
async def test_pause_waits_for_requests_and_background_responses_that_finish(
    fake_sglang: SimpleNamespace,
) -> None:
    manager = FakeManager()
    gate = AdmissionGate()
    gate.count = 1
    responses = SimpleNamespace(background_tasks={"resp_1": object()})
    hooks = EngineHooks(SglangEngine(manager, gate, responses), KV)

    async def finish() -> None:
        await asyncio.sleep(0.05)
        assert manager.calls == []
        gate.count = 0
        await asyncio.sleep(0.05)
        assert manager.calls == []
        responses.background_tasks.clear()

    await asyncio.gather(hooks.pause(), finish())

    assert gate.closed
    assert manager.calls == PAUSE_KV
    await hooks.resume()
    assert not gate.closed


def test_plugin_does_nothing_in_a_server_serve_did_not_start(
    fake_sglang: SimpleNamespace,
) -> None:
    _sglang.plugin()

    assert fake_sglang.registered == []


def test_plugin_does_nothing_in_sglangs_child_processes(
    fake_sglang: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    monkeypatch.setattr(_sglang.multiprocessing, "parent_process", object)

    _sglang.plugin()

    assert fake_sglang.registered == []


def test_plugin_puts_before_hooks_on_run_server_and_launch_server(
    fake_sglang: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")

    _sglang.plugin()

    assert fake_sglang.registered == [
        (RUN_SERVER, _sglang.before_run_server, "before"),
        (LAUNCH_SERVER, _sglang.before_launch_server, "before"),
    ]


@pytest.mark.parametrize(
    "field, flag",
    [
        ("encoder_only", "--encoder-only"),
        ("smg_grpc_mode", "--smg-grpc-mode"),
        ("grpc_mode", "--grpc-mode"),
        ("use_ray", "--use-ray"),
    ],
)
def test_run_server_refuses_the_servers_the_hooks_never_reach(
    fake_sglang: SimpleNamespace, hook_socket: str, field: str, flag: str
) -> None:
    with pytest.raises(SnapshotError, match=flag):
        _sglang.before_run_server(server_args(**{field: True}))

    # The engine is named even when the hooks are refused.
    assert engine_marker(hook_socket) == "sglang"


def test_run_server_lets_the_http_server_start(
    fake_sglang: SimpleNamespace, hook_socket: str
) -> None:
    assert _sglang.before_run_server(server_args=server_args()) is None


@pytest.mark.parametrize("keyword", [False, True])
def test_launch_server_gates_the_app_and_passes_a_launch_callback(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    keyword: bool,
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    call_args = server_args()

    if keyword:
        args, kwargs = _sglang.before_launch_server(server_args=call_args)
    else:
        args, kwargs = _sglang.before_launch_server(call_args)

    assert (args, kwargs["server_args"] if keyword else args[0]) == (
        () if keyword else (call_args,),
        call_args,
    )
    assert callable(kwargs["launch_callback"])
    ((middleware, options),) = fake_sglang.app.middleware
    assert middleware is GateMiddleware
    assert isinstance(options["gate"], AdmissionGate)
    assert fake_sglang.app.router.lifespan_context is not sglang_lifespan
    assert engine_marker(hook_socket) == "sglang"


@pytest.mark.parametrize(
    "overrides, env, message",
    [
        ({"enable_memory_saver": False}, {}, "--enable-memory-saver"),
        ({"tokenizer_worker_num": 2}, {}, "--tokenizer-worker-num is 2"),
        ({"enable_http2": True}, {}, "--enable-http2"),
        ({"grpc_port": 30001}, {}, "--grpc-port"),
        ({}, {"SGLANG_GRPC_PORT": 30001}, "--grpc-port"),
        ({"weight_cache_mode": "daemon"}, {}, "--weight-cache-mode is 'daemon'"),
        ({}, {"SGLANG_RUST_SERVER": True}, "SGLANG_RUST_SERVER"),
    ],
)
def test_launch_server_refuses_a_server_the_hooks_cannot_serve(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    env: dict[str, Any],
    message: str,
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    for name, value in env.items():
        getattr(fake_sglang.envs, name).value = value

    with pytest.raises(SnapshotError, match=message):
        _sglang.before_launch_server(server_args(**overrides))

    assert fake_sglang.app.middleware == []


@pytest.mark.parametrize(
    "call_kwargs",
    [{"launch_callback": print}, {}],
    ids=["keyword", "positional"],
)
def test_launch_server_refuses_a_launch_callback_that_is_there(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    call_kwargs: dict[str, Any],
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    args: tuple[Any, ...] = (server_args(),)
    if not call_kwargs:
        args += (None, None, None, None, print)

    with pytest.raises(SnapshotError, match="launch_callback"):
        _sglang.before_launch_server(*args, **call_kwargs)


def test_a_grpc_port_is_refused_without_smg_grpc_mode(
    fake_sglang: SimpleNamespace,
) -> None:
    # SGLang 1.0.0 has no smg_grpc_mode and still serves --grpc-port.
    config = server_args(grpc_port=30001)
    del config.smg_grpc_mode

    with pytest.raises(SnapshotError, match="--grpc-port"):
        _sglang.checked_release(KV, config)


def test_launch_server_lets_a_grpc_port_through_before_the_native_listener(
    fake_sglang: SimpleNamespace, hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # v0.5.11 to v0.5.15 set grpc_port to --port + 10000 and never listen on it.
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    monkeypatch.delattr(
        sys.modules["sglang.srt.entrypoints.http_server"],
        "_start_native_grpc_server_for_runtime",
    )

    _sglang.before_launch_server(server_args(grpc_port=40000))

    assert len(fake_sglang.app.middleware) == 1


def test_a_weights_release_that_deletes_its_checkpoint_frees_only_the_kv_cache(
    fake_sglang: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    config = server_args(delete_ckpt_after_loading=True)

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.snapshot"):
        assert _sglang.checked_release(WEIGHTS_AND_KV, config) == KV

    assert "--delete-ckpt-after-loading" in caplog.text


@pytest.mark.parametrize(
    "algorithm", ["EAGLE", "EAGLE3", "NEXTN", "STANDALONE", "DFLASH"]
)
def test_a_weights_release_with_a_draft_model_frees_only_the_kv_cache(
    fake_sglang: SimpleNamespace, caplog: pytest.LogCaptureFixture, algorithm: str
) -> None:
    config = server_args(speculative_algorithm=algorithm)

    with caplog.at_level(logging.WARNING, logger="baseten.bdn.snapshot"):
        assert _sglang.checked_release(WEIGHTS_AND_KV, config) == KV

    assert "releasing only the KV cache" in caplog.text


@pytest.mark.parametrize("algorithm", [None, "NGRAM"])
def test_a_weights_release_without_a_draft_model_frees_the_weights(
    fake_sglang: SimpleNamespace, algorithm: str | None
) -> None:
    config = server_args(speculative_algorithm=algorithm)

    assert _sglang.checked_release(WEIGHTS_AND_KV, config) == WEIGHTS_AND_KV


def test_launch_server_reads_the_resolved_arguments_from_v0_5_19(
    fake_sglang: SimpleNamespace, hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "kv_cache")
    resolved: list[bool] = []
    call_args = server_args(
        resolve_once=lambda: resolved.append(True),
        view=server_args(enable_memory_saver=False),
    )

    with pytest.raises(SnapshotError, match="--enable-memory-saver"):
        _sglang.before_launch_server(call_args)

    assert resolved == [True]


@contextlib.contextmanager
def running_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """An event loop on a thread of its own, as the server's loop is to the
    warmup thread."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


def server_loop_of(loop: asyncio.AbstractEventLoop | None) -> concurrent.futures.Future:
    future: concurrent.futures.Future = concurrent.futures.Future()
    if loop is not None:
        future.set_result(loop)
    return future


def test_launch_callback_serves_the_hooks_on_the_server_loop(
    fake_sglang: SimpleNamespace, hook_socket: str
) -> None:
    manager = fake_sglang.state.tokenizer_manager
    with running_loop() as loop:
        callback = _sglang.launch_callback(KV, AdmissionGate(), server_loop_of(loop))

        callback()

        server = manager.baseten_bdn_snapshot_hooks
        try:
            assert call(hook_socket, "GET", "/v1/snapshot/ready")[0] == 204
            status, body = call(
                hook_socket, "POST", "/v1/snapshot/pause", accept_json=True
            )
            assert status == 200
            assert [phase["phase"] for phase in json.loads(body)["phases"]] == [
                "wait_idle",
                "pause_generation",
                "wait_scheduler_idle",
                "release_memory",
                "pause",
            ]
        finally:
            asyncio.run_coroutine_threadsafe(server.close(), loop).result()

    assert fake_sglang.killed == []
    assert manager.calls == PAUSE_KV


@pytest.mark.parametrize(
    "quantization, pause_calls",
    [
        ("modelopt", PAUSE_KV),
        ("modelopt_fp8", PAUSE_KV),
        ("modelopt_fp4", PAUSE_KV),
        ("auto-round-int8", PAUSE_KV),
        ("fp8", PAUSE_WEIGHTS),
        (None, PAUSE_WEIGHTS),
    ],
)
def test_launch_callback_keeps_the_weights_the_reload_cannot_load(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    quantization: str | None,
    pause_calls: list[str],
) -> None:
    # ModelConfig sets quantization from the checkpoint's config when
    # --quantization does not name it (v1.0.0 configs/model_config.py).
    manager = fake_sglang.state.tokenizer_manager
    manager.model_config.quantization = quantization
    with running_loop() as loop:
        callback = _sglang.launch_callback(
            WEIGHTS_AND_KV, AdmissionGate(), server_loop_of(loop)
        )

        callback()

        server = manager.baseten_bdn_snapshot_hooks
        try:
            status, _ = call(
                hook_socket, "POST", "/v1/snapshot/pause", accept_json=True
            )
            assert status == 200
        finally:
            asyncio.run_coroutine_threadsafe(server.close(), loop).result()

    assert manager.calls == pause_calls


@pytest.mark.parametrize(
    "problem",
    ["no-tokenizer-manager", "responses-without-background-tasks", "no-server-loop"],
)
def test_launch_callback_stops_sglang_when_the_hooks_cannot_start(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    monkeypatch.setattr(_sglang, "START_TIMEOUT_SEC", 0.05)
    loop = None
    if problem == "no-tokenizer-manager":
        fake_sglang.state.tokenizer_manager = None
    elif problem == "responses-without-background-tasks":
        fake_sglang.app.state.openai_serving_responses = SimpleNamespace()
    with running_loop() as server_loop:
        if problem != "no-server-loop":
            loop = server_loop
        callback = _sglang.launch_callback(KV, AdmissionGate(), server_loop_of(loop))

        callback()

    assert fake_sglang.killed == [os.getpid()]
    assert not os.path.exists(hook_socket)


async def test_the_recorded_server_loop_is_the_one_the_lifespan_runs_on(
    fake_sglang: SimpleNamespace,
) -> None:
    server_loop = _sglang.record_server_loop(fake_sglang.app)

    async with fake_sglang.app.router.lifespan_context(fake_sglang.app):
        pass

    assert server_loop.result(timeout=0) is asyncio.get_running_loop()


def test_serve_runs_sglang_serve_with_the_release_for_the_plugin(
    fake_sglang: SimpleNamespace, hook_socket: str
) -> None:
    sglang_adapter.serve(SERVE_ARGS, release="weights,kv_cache")

    assert fake_sglang.ran == [(["sglang", "serve", *SERVE_ARGS], "weights,kv_cache")]


def test_serve_without_a_socket_runs_sglang_serve_without_the_hooks(
    fake_sglang: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SNAPSHOT_SERVER_SOCKET", raising=False)

    sglang_adapter.serve(SERVE_ARGS)

    assert fake_sglang.ran == [(["sglang", "serve", *SERVE_ARGS], None)]


@pytest.mark.parametrize(
    "plugins, expected",
    [
        (None, None),
        ("", ""),
        ("custom", f"custom,{PLUGIN_NAME}"),
        (f"{PLUGIN_NAME},custom", f"{PLUGIN_NAME},custom"),
    ],
)
def test_serve_adds_the_plugin_to_an_sglang_plugins_list(
    fake_sglang: SimpleNamespace,
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    plugins: str | None,
    expected: str | None,
) -> None:
    if plugins is not None:
        monkeypatch.setenv("SGLANG_PLUGINS", plugins)

    sglang_adapter.serve(SERVE_ARGS)

    assert os.environ.get("SGLANG_PLUGINS") == expected


def test_serve_refuses_an_sglang_without_plugins(
    fake_sglang: SimpleNamespace, hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", None)

    with pytest.raises(SnapshotError, match="0.5.11"):
        sglang_adapter.serve(SERVE_ARGS)

    assert fake_sglang.ran == []


def test_serve_refuses_a_release_it_does_not_know(fake_sglang: SimpleNamespace) -> None:
    release: Any = "weights"

    with pytest.raises(ValueError):
        sglang_adapter.serve(SERVE_ARGS, release=release)

    assert fake_sglang.ran == []


def test_python_m_runs_serve_with_the_process_arguments(
    fake_sglang: SimpleNamespace, hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["sglang.py", *SERVE_ARGS])

    with warnings.catch_warnings():
        # The module is already imported here, which runpy warns about.
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("baseten.bdn.snapshot.adapters.sglang", run_name="__main__")

    assert fake_sglang.ran == [(["sglang", "serve", *SERVE_ARGS], "kv_cache")]


def test_the_child_runs_sglang_serve_with_the_release_and_the_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[tuple[list[str], str]] = []
    monkeypatch.setattr(
        sglang_adapter,
        "serve",
        lambda argv, *, release: served.append((list(argv), release)),
    )
    command = _launch._child_command("sglang", "weights,kv_cache", SERVE_ARGS)
    monkeypatch.setattr(sys, "argv", [command[2], *command[3:]])

    runpy.run_module(_launch._CHILD_MODULE, run_name="__main__")

    assert served == [(SERVE_ARGS, "weights,kv_cache")]


def test_start_runs_the_sglang_adapter_in_a_child_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def exited(command: list[str]) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(poll=lambda: 3)

    monkeypatch.setattr(_launch.subprocess, "Popen", exited)

    with pytest.raises(RuntimeError, match="SGLang exited with code 3"):
        sglang_adapter.start("--model-path /models/qwen --enable-memory-saver")

    ((command,),) = [commands]
    assert command[3:6] == ["sglang", "kv_cache", "--model-path"]
    assert command[-2] == "--port"


def test_the_package_declares_the_sglang_plugin() -> None:
    (entry_point,) = [
        e for e in entry_points(group="sglang.srt.plugins") if e.name == PLUGIN_NAME
    ]

    assert entry_point.load() is _sglang.plugin
