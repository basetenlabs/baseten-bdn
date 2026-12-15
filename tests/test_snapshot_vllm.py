from __future__ import annotations

import asyncio
import json
import logging
import os
import runpy
import sys
import warnings
from collections.abc import Iterator
from importlib.metadata import entry_points
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import pytest

from baseten.bdn import snapshot
from baseten.bdn.snapshot._server import logger
from baseten.bdn.snapshot.adapters import _engine, _launch, _vllm
from baseten.bdn.snapshot.adapters import vllm as vllm_adapter
from baseten.bdn.snapshot.adapters._engine import (
    RELEASE_ENV,
    EngineHooks,
    configure_logging,
)
from baseten.bdn.snapshot.adapters._gate import AdmissionGate, GateMiddleware
from baseten.bdn.snapshot.adapters._vllm import (
    PLUGIN_NAME,
    CustomRelease,
    EndpointPlugin,
    VllmEngine,
    plugin,
)
from tests.test_snapshot import call, unix_only

KV = ("kv_cache",)
WEIGHTS_AND_KV = ("weights", "kv_cache")


class FakeClient:
    """The AsyncLLM calls the adapter makes, recorded in order. The v0.29
    client counts requests with get_num_unfinished_requests, the v0.26 one only
    through output_processor, and only the v0.31 client has
    release_kv_cache_memory."""

    def __init__(
        self,
        *,
        enable_sleep_mode: bool = True,
        with_method: bool = True,
        discards_kv_cache: bool = True,
    ) -> None:
        self.calls: list[str] = []
        self.in_flight = 0
        self.prefix_cache_resets = True
        self.sleeping = False
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                enable_sleep_mode=enable_sleep_mode,
                model="/models/qwen",
                revision=None,
                runner_type="generate",
            ),
            speculative_config=None,
        )
        if with_method:
            self.get_num_unfinished_requests = lambda: self.in_flight
        else:
            self.output_processor = SimpleNamespace(
                get_num_unfinished_requests=lambda: self.in_flight
            )
        if discards_kv_cache:
            self.release_kv_cache_memory = self._release_kv_cache_memory

    async def is_sleeping(self) -> bool:
        return self.sleeping

    async def sleep(self, level: int = 1, mode: str = "abort") -> None:
        self.calls.append(f"sleep level={level} mode={mode}")

    async def pause_generation(self, *, mode: str = "abort") -> None:
        self.calls.append(f"pause_generation mode={mode}")

    async def _release_kv_cache_memory(self) -> None:
        self.calls.append("release_kv_cache_memory")

    async def wake_up(self, tags: list[str] | None = None) -> None:
        self.calls.append(f"wake_up {tags}")

    async def collective_rpc(self, method: str) -> None:
        self.calls.append(f"collective_rpc {method}")

    async def reset_prefix_cache(self) -> bool:
        self.calls.append("reset_prefix_cache")
        return self.prefix_cache_resets

    async def reset_mm_cache(self) -> None:
        self.calls.append("reset_mm_cache")

    async def reset_encoder_cache(self) -> None:
        self.calls.append("reset_encoder_cache")


class FakeApp:
    """What attach_router uses of the Starlette app vLLM builds."""

    def __init__(self) -> None:
        self.state = SimpleNamespace()
        self.middleware: list[tuple[type, dict[str, Any]]] = []
        self.middleware_stack: object | None = None

    def add_middleware(self, middleware_class: type, **options: Any) -> None:
        if self.middleware_stack is not None:
            raise RuntimeError("Cannot add middleware after an application has started")
        self.middleware.append((middleware_class, options))


LEVEL_2 = [
    "sleep level=2 mode=wait",
    "wake_up ['weights']",
    "collective_rpc reload_weights",
    "wake_up ['kv_cache']",
]

# Keyed by the release and whether the client can free the KV cache alone.
EXPECTED_CALLS: dict[tuple[tuple[str, ...], bool], list[str]] = {
    (KV, True): [
        "pause_generation mode=wait",
        "release_kv_cache_memory",
        "wake_up ['kv_cache']",
    ],
    (KV, False): [
        "sleep level=1 mode=wait",
        "wake_up ['weights']",
        "wake_up ['kv_cache']",
    ],
    (WEIGHTS_AND_KV, True): LEVEL_2,
    (WEIGHTS_AND_KV, False): LEVEL_2,
}


@pytest.fixture(autouse=True)
def multiprocessing_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)


@pytest.fixture
def fast_idle_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_engine, "IDLE_POLL_SEC", 0.01)


def gated_state(app: FakeApp | None = None) -> SimpleNamespace:
    app = app or FakeApp()
    EndpointPlugin(KV).attach_router(app)
    return app.state


async def started_hooks(
    client: FakeClient, tags: tuple[str, ...] = KV, args: Any = None
) -> SimpleNamespace:
    state = gated_state()
    await EndpointPlugin(tags).init_state(
        client, state, args or SimpleNamespace(api_server_count=1)
    )
    return state


async def post(path: str, route: str) -> tuple[int, Any]:
    status, body = await asyncio.to_thread(call, path, "POST", route, accept_json=True)
    return status, json.loads(body)


@pytest.mark.parametrize("tags", [KV, WEIGHTS_AND_KV])
@pytest.mark.parametrize("with_method", [True, False])
@pytest.mark.parametrize("discards_kv_cache", [True, False])
async def test_pause_and_resume_call_vllm_in_order(
    tags: tuple[str, ...], with_method: bool, discards_kv_cache: bool
) -> None:
    client = FakeClient(with_method=with_method, discards_kv_cache=discards_kv_cache)
    hooks = EngineHooks(VllmEngine(client, AdmissionGate()), tags)

    await hooks.pause()
    await hooks.resume()

    assert client.calls == EXPECTED_CALLS[(tags, discards_kv_cache)]


async def test_pause_logs_each_step_and_names_the_weights_source(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="baseten.bdn.snapshot")
    hooks = EngineHooks(VllmEngine(FakeClient(), AdmissionGate()), WEIGHTS_AND_KV)

    await hooks.pause()

    messages = [record.getMessage() for record in caplog.records]
    ended = [m.split()[3] for m in messages if m.startswith("engine phase ended")]
    assert ended == ["phase=wait_idle", "phase=sleep"]
    assert "engine phase started phase=sleep" in messages
    assert "released the weights; resume reloads them from /models/qwen" in messages


@pytest.mark.parametrize("with_method", [True, False])
@pytest.mark.usefixtures("fast_idle_poll")
async def test_pause_waits_for_a_running_request(with_method: bool) -> None:
    client = FakeClient(with_method=with_method)
    client.in_flight = 1
    gate = AdmissionGate()
    hooks = EngineHooks(VllmEngine(client, gate), KV)

    task = asyncio.ensure_future(hooks.pause())
    await asyncio.sleep(0.05)
    assert not task.done()
    assert gate.closed
    client.in_flight = 0
    await task

    assert client.calls[-1] == "release_kv_cache_memory"


@pytest.mark.usefixtures("fast_idle_poll")
async def test_a_pause_that_waits_logs_the_running_requests(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_engine, "IDLE_LOG_SEC", 0.03)
    client = FakeClient()
    client.in_flight = 2
    hooks = EngineHooks(VllmEngine(client, AdmissionGate()), KV)

    with caplog.at_level(logging.INFO, logger="baseten.bdn.snapshot"):
        task = asyncio.ensure_future(hooks.pause())
        await asyncio.sleep(0.05)
        client.in_flight = 1
        await asyncio.sleep(0.05)
        client.in_flight = 0
        await task

    waits = [r.getMessage() for r in caplog.records if "pause waits" in r.getMessage()]
    assert waits[0] == "pause waits for running requests running=2"
    assert waits[-1] == "pause waits for running requests running=1"


async def test_a_pause_with_nothing_running_logs_no_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    hooks = EngineHooks(VllmEngine(FakeClient(), AdmissionGate()), KV)

    with caplog.at_level(logging.INFO, logger="baseten.bdn.snapshot"):
        await hooks.pause()

    assert not [r for r in caplog.records if "pause waits" in r.getMessage()]


@pytest.mark.usefixtures("fast_idle_poll")
async def test_pause_waits_for_a_request_the_gate_let_through() -> None:
    client = FakeClient()
    gate = AdmissionGate()
    gate.count = 1
    hooks = EngineHooks(VllmEngine(client, gate), KV)

    task = asyncio.ensure_future(hooks.pause())
    await asyncio.sleep(0.05)
    assert not task.done()
    gate.count = 0
    await task

    assert client.calls[-1] == "release_kv_cache_memory"


@pytest.mark.usefixtures("fast_idle_poll")
async def test_pause_waits_for_a_background_response_between_turns() -> None:
    # Between two turns of a background Responses generation, for example
    # while it awaits a tool call, neither the gate nor the engine counts it.
    client = FakeClient()
    responses = SimpleNamespace(background_tasks={"resp_1": object()})
    hooks = EngineHooks(VllmEngine(client, AdmissionGate(), responses), KV)

    task = asyncio.ensure_future(hooks.pause())
    await asyncio.sleep(0.05)
    assert not task.done()
    assert client.calls == []
    responses.background_tasks.clear()
    await task

    assert client.calls[-1] == "release_kv_cache_memory"


@pytest.mark.parametrize("tags", [KV, WEIGHTS_AND_KV])
async def test_pause_refuses_an_engine_that_already_sleeps(
    tags: tuple[str, ...],
) -> None:
    client = FakeClient()
    client.sleeping = True
    hooks = EngineHooks(VllmEngine(client, AdmissionGate()), tags)

    with pytest.raises(snapshot.SnapshotError, match="already sleeping"):
        await hooks.pause()

    assert client.calls == []


async def test_resume_opens_the_gate_after_the_memory_is_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = AdmissionGate()
    client = FakeClient()
    hooks = EngineHooks(VllmEngine(client, gate), KV)
    await hooks.pause()
    assert gate.closed

    async def wake_up(tags: list[str] | None = None) -> None:
        assert gate.closed
        client.calls.append(f"wake_up {tags}")

    monkeypatch.setattr(client, "wake_up", wake_up)
    await hooks.resume()

    assert not gate.closed
    assert client.calls[-1] == "wake_up ['kv_cache']"


def test_in_flight_refuses_a_client_that_cannot_count() -> None:
    client = FakeClient()
    del client.get_num_unfinished_requests

    with pytest.raises(snapshot.SnapshotError, match="cannot count"):
        VllmEngine(client, AdmissionGate()).in_flight()


def test_in_flight_is_the_larger_of_the_gate_and_the_engine() -> None:
    client = FakeClient()
    gate = AdmissionGate()
    engine = VllmEngine(client, gate)

    gate.count, client.in_flight = 2, 1
    assert engine.in_flight() == 2
    gate.count, client.in_flight = 1, 3
    assert engine.in_flight() == 3


class Recorded:
    """An ASGI app that records the requests that reach it."""

    def __init__(self, gate: AdmissionGate) -> None:
        self.gate = gate
        self.counts: list[int] = []

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        self.counts.append(self.gate.count)


async def through_gate(
    gate: AdmissionGate, scope: dict[str, Any]
) -> tuple[Recorded, list[dict[str, Any]]]:
    app = Recorded(gate)
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "websocket.connect"}

    async def send(message: Any) -> None:
        sent.append(message)

    await GateMiddleware(app, gate)(scope, receive, send)
    return app, sent


async def test_the_gate_counts_inference_requests_and_lets_health_checks_pass() -> None:
    gate = AdmissionGate()

    app, _ = await through_gate(gate, {"type": "http", "method": "POST"})
    assert app.counts == [1]
    assert gate.count == 0

    gate.closed = True
    app, sent = await through_gate(gate, {"type": "http", "method": "GET"})
    assert app.counts == [0]
    assert sent == []


async def test_a_closed_gate_turns_new_requests_away_with_503() -> None:
    gate = AdmissionGate()
    gate.closed = True

    app, sent = await through_gate(gate, {"type": "http", "method": "POST"})

    assert app.counts == []
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 503
    assert (b"retry-after", b"1") in sent[0]["headers"]
    assert json.loads(sent[1]["body"]) == {
        "error": "the server is pausing for a snapshot, retry"
    }


@pytest.mark.parametrize("denial", [True, False])
async def test_a_closed_gate_turns_new_websocket_sessions_away(denial: bool) -> None:
    gate = AdmissionGate()
    gate.closed = True
    extensions = {"websocket.http.response": {}} if denial else {}

    app, sent = await through_gate(
        gate, {"type": "websocket", "extensions": extensions}
    )

    assert app.counts == []
    if denial:
        assert sent[0]["type"] == "websocket.http.response.start"
        assert sent[0]["status"] == 503
    else:
        assert sent == [{"type": "websocket.close", "code": 1013}]


async def test_a_server_serve_did_not_start_gets_no_gate_and_no_hooks(
    hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(RELEASE_ENV, raising=False)
    app = FakeApp()
    unstarted = plugin()

    unstarted.attach_router(app)
    await unstarted.init_state(FakeClient(), app.state, SimpleNamespace())

    assert app.middleware == []
    assert vars(app.state) == {}
    assert not os.path.exists(hook_socket)
    assert not os.path.exists(f"{hook_socket}.engine")


@pytest.mark.parametrize(
    "value, tags", [("kv_cache", KV), ("weights,kv_cache", WEIGHTS_AND_KV)]
)
def test_the_plugin_serves_the_release_serve_chose(
    monkeypatch: pytest.MonkeyPatch, value: str, tags: tuple[str, ...]
) -> None:
    monkeypatch.setenv(RELEASE_ENV, value)

    assert plugin().release == tags


def test_the_plugin_refuses_a_release_serve_cannot_have_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "weights")

    with pytest.raises(snapshot.SnapshotError, match=RELEASE_ENV):
        plugin()


@unix_only
async def test_init_state_serves_the_hooks_and_reports_each_step(
    hook_socket: str,
) -> None:
    client = FakeClient()
    state = await started_hooks(client)
    try:
        status, _ = await asyncio.to_thread(
            call, hook_socket, "GET", "/v1/snapshot/ready"
        )
        assert status == 204

        status, body = await post(hook_socket, "/v1/snapshot/pause")
        assert status == 200
        assert [phase["phase"] for phase in body["phases"]] == [
            "wait_idle",
            "pause_generation",
            "release_kv_cache",
            "pause",
        ]

        status, body = await post(hook_socket, "/v1/snapshot/resume")
        assert status == 200
        assert [phase["phase"] for phase in body["phases"]] == [
            "wake_kv_cache",
            "resume_admissions",
            "resume",
        ]
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert client.calls == EXPECTED_CALLS[(KV, True)]
    assert engine_marker(hook_socket) == "vllm"


def engine_marker(socket_path: str) -> str:
    with open(f"{socket_path}.engine", encoding="utf-8") as marker:
        return marker.read()


def responses_without_background_tasks(state: SimpleNamespace) -> None:
    state.openai_serving_responses = SimpleNamespace()


@pytest.mark.parametrize(
    "client_options, env, args, change_state, message",
    [
        ({"enable_sleep_mode": False}, {}, {}, None, "--enable-sleep-mode"),
        ({}, {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}, {}, None, "cannot sleep"),
        ({}, {}, {"api_server_count": 2}, None, "--api-server-count is 2"),
        ({}, {}, {"data_parallel_size": 2}, None, "--data-parallel-size is 2"),
        ({}, {}, {}, responses_without_background_tasks, "background_tasks"),
    ],
)
@unix_only
async def test_init_state_stops_a_server_the_hooks_cannot_serve(
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    client_options: dict[str, Any],
    env: dict[str, str],
    args: dict[str, Any],
    change_state: Any,
    message: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    state = gated_state()
    if change_state is not None:
        change_state(state)

    with pytest.raises(snapshot.SnapshotError, match=message):
        await EndpointPlugin(KV).init_state(
            FakeClient(**client_options),
            state,
            SimpleNamespace(**{"api_server_count": 1, **args}),
        )

    assert not hasattr(state, "baseten_bdn_snapshot_hooks")
    assert not os.path.exists(hook_socket)
    # The engine is named even when the hooks are refused.
    assert engine_marker(hook_socket) == "vllm"


@unix_only
async def test_init_state_stops_the_server_when_another_serves_the_socket(
    hook_socket: str,
) -> None:
    async def nothing() -> None:
        pass

    async with snapshot.AsyncHookServer(pause=nothing, resume=nothing):
        with pytest.raises(snapshot.SnapshotError, match="already served"):
            await started_hooks(FakeClient())


async def test_init_state_without_an_engine_does_nothing(hook_socket: str) -> None:
    state = gated_state()

    await EndpointPlugin(KV).init_state(None, state, SimpleNamespace())

    assert not os.path.exists(hook_socket)
    assert not os.path.exists(f"{hook_socket}.engine")


def with_drafter(preserve: list[str], ngram: bool = False) -> FakeClient:
    client = FakeClient()
    target = SimpleNamespace()
    client.vllm_config.speculative_config = SimpleNamespace(
        target_model_config=target,
        draft_model_config=target if ngram else SimpleNamespace(),
    )
    client.vllm_config.model_config.sleep_preserve_parameter_names = preserve
    return client


@pytest.mark.parametrize("preserve", [[], ["draft.*"], ["*"]])
@unix_only
async def test_a_weights_release_with_a_draft_model_frees_only_the_kv_cache(
    hook_socket: str, caplog: pytest.LogCaptureFixture, preserve: list[str]
) -> None:
    client = with_drafter(preserve)
    state = await started_hooks(client, WEIGHTS_AND_KV)
    try:
        await post(hook_socket, "/v1/snapshot/pause")
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert client.calls == ["pause_generation mode=wait", "release_kv_cache_memory"]
    warning = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert "releasing only the KV cache" in warning.getMessage()


@unix_only
async def test_a_weights_release_with_ngram_speculation_frees_the_weights(
    hook_socket: str,
) -> None:
    client = with_drafter([], ngram=True)
    state = await started_hooks(client, WEIGHTS_AND_KV)
    try:
        await post(hook_socket, "/v1/snapshot/pause")
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert client.calls == ["sleep level=2 mode=wait"]


def with_dense_modules(
    monkeypatch: pytest.MonkeyPatch, runner_type: str, dense_modules: Any
) -> tuple[FakeClient, list[Any]]:
    """A client whose model vLLM's try_get_dense_modules reads as having
    Sentence-Transformers Dense layers, or not when ``dense_modules`` is None,
    and the models it was asked about. The config shape is
    sentence-transformers/LaBSE's 2_Dense/config.json."""
    looked_up: list[Any] = []

    def try_get_dense_modules(model: str, revision: str | None = None) -> Any:
        looked_up.append((model, revision))
        return dense_modules

    for name in ("vllm", "vllm.transformers_utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    config = ModuleType("vllm.transformers_utils.config")
    config.__dict__["try_get_dense_modules"] = try_get_dense_modules
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", config)
    client = FakeClient()
    client.vllm_config.model_config.runner_type = runner_type
    return client, looked_up


LABSE_DENSE = [
    {
        "in_features": 768,
        "out_features": 768,
        "bias": True,
        "activation_function": "torch.nn.modules.activation.Tanh",
        "folder": "2_Dense",
    }
]


@unix_only
async def test_a_weights_release_with_sentence_transformers_dense_layers_frees_only_the_kv_cache(
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, looked_up = with_dense_modules(monkeypatch, "pooling", LABSE_DENSE)
    state = await started_hooks(client, WEIGHTS_AND_KV)
    try:
        await post(hook_socket, "/v1/snapshot/pause")
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert client.calls == ["pause_generation mode=wait", "release_kv_cache_memory"]
    assert looked_up == [("/models/qwen", None)]
    warning = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert "Sentence-Transformers Dense layers" in warning.getMessage()


@pytest.mark.parametrize(
    "runner_type, dense_modules",
    [("pooling", None), ("generate", LABSE_DENSE)],
    ids=["pooling-without-dense", "generate-with-dense"],
)
@unix_only
async def test_a_weights_release_without_a_pooler_projector_frees_the_weights(
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    runner_type: str,
    dense_modules: Any,
) -> None:
    client, _ = with_dense_modules(monkeypatch, runner_type, dense_modules)
    state = await started_hooks(client, WEIGHTS_AND_KV)
    try:
        await post(hook_socket, "/v1/snapshot/pause")
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert client.calls == ["sleep level=2 mode=wait"]


def parsed_launch(argv: list[str]) -> SimpleNamespace:
    """vLLM's argument parser, reduced to the flags check_launch reads."""
    return SimpleNamespace(
        grpc="--grpc" in argv,
        headless="--headless" in argv,
        api_server_count=0 if "--api-server-count=0" in argv else None,
    )


class FakeApiServer(ModuleType):
    """vllm.entrypoints.openai.api_server before 0.26.0, recording its calls."""

    def __init__(self) -> None:
        super().__init__("vllm.entrypoints.openai.api_server")
        self.calls: list[Any] = []
        self.app = FakeApp()
        # What Starlette holds once vLLM's build_app has built the stack.
        self.app.middleware_stack = object()
        self.parsed = SimpleNamespace(model="from-model-flag", model_tag="from-tag")
        parsed, calls = self.parsed, self.calls

        class Parser:
            def __init__(self, description: str) -> None:
                pass

            def parse_args(self, argv: list[str]) -> SimpleNamespace:
                calls.append(("parse_args", argv))
                vars(parsed).update(vars(parsed_launch(argv)))
                return parsed

        self.FlexibleArgumentParser = Parser

    def build_app(self, *args: Any, **kwargs: Any) -> FakeApp:
        self.calls.append(("build_app", args, kwargs))
        return self.app

    async def init_app_state(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("init_app_state", args, kwargs))

    def cli_env_setup(self) -> None:
        self.calls.append(("cli_env_setup",))

    def make_arg_parser(self, parser: Any) -> Any:
        return parser

    def validate_parsed_serve_args(self, args: Any) -> None:
        self.calls.append(("validate", args))

    def run_server(self, args: Any) -> tuple[str, Any]:
        return ("run_server", args)


def fake_vllm(
    monkeypatch: pytest.MonkeyPatch, *, endpoint_plugins: bool
) -> tuple[FakeApiServer, list[Any]]:
    """Puts the vLLM modules serve() imports into sys.modules and records the run."""
    ran: list[Any] = []
    server = FakeApiServer()

    def module(name: str, **attributes: Any) -> None:
        mod = ModuleType(name)
        mod.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, mod)

    class ServeSubcommand:
        @staticmethod
        def cmd(args: Any) -> None:
            ran.append(("vllm", list(sys.argv)))

    def main() -> None:
        ServeSubcommand().cmd(parsed_launch(sys.argv[2:]))

    plugins = {"load_endpoint_plugins": object()} if endpoint_plugins else {}
    module("uvloop", run=lambda coroutine: ran.append(("uvloop.run", coroutine)))
    module("vllm")
    module("vllm.envs")
    module("vllm.plugins", **plugins)
    module("vllm.entrypoints")
    module("vllm.entrypoints.openai", api_server=server)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.openai.api_server", server)
    module("vllm.entrypoints.cli")
    module("vllm.entrypoints.cli.serve", ServeSubcommand=ServeSubcommand)
    module("vllm.entrypoints.cli.main", main=main)
    monkeypatch.setattr(sys, "argv", ["start.py"])
    monkeypatch.delenv(RELEASE_ENV, raising=False)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.setattr(vllm_adapter, "_installed_plugin_names", lambda: ["platform"])
    return server, ran


@pytest.mark.parametrize("release", ["kv_cache", "weights,kv_cache"])
@pytest.mark.usefixtures("hook_socket")
def test_serve_lists_the_plugin_and_runs_vllm_serve(
    monkeypatch: pytest.MonkeyPatch, release: Any
) -> None:
    server, ran = fake_vllm(monkeypatch, endpoint_plugins=True)

    vllm_adapter.serve(["model", "--enable-sleep-mode"], release=release)

    assert ran == [("vllm", ["vllm", "serve", "model", "--enable-sleep-mode"])]
    assert os.environ["VLLM_PLUGINS"] == f"platform,{PLUGIN_NAME}"
    assert os.environ[RELEASE_ENV] == release
    assert server.calls == []


@pytest.mark.parametrize(
    "current, listed",
    [
        ("custom", f"custom,{PLUGIN_NAME}"),
        ("", PLUGIN_NAME),
        (f"{PLUGIN_NAME},custom", f"{PLUGIN_NAME},custom"),
    ],
)
@pytest.mark.usefixtures("hook_socket")
def test_serve_adds_the_plugin_to_a_vllm_plugins_the_server_set(
    monkeypatch: pytest.MonkeyPatch, current: str, listed: str
) -> None:
    fake_vllm(monkeypatch, endpoint_plugins=True)
    monkeypatch.setenv("VLLM_PLUGINS", current)

    vllm_adapter.serve(["model"])

    assert os.environ["VLLM_PLUGINS"] == listed


@pytest.mark.parametrize("endpoint_plugins", [True, False])
def test_serve_without_a_socket_runs_vllm_as_it_is(
    monkeypatch: pytest.MonkeyPatch, endpoint_plugins: bool
) -> None:
    monkeypatch.delenv("SNAPSHOT_SERVER_SOCKET", raising=False)
    server, ran = fake_vllm(monkeypatch, endpoint_plugins=endpoint_plugins)
    original = server.build_app

    vllm_adapter.serve(["model", "--grpc"])

    assert "VLLM_PLUGINS" not in os.environ
    assert RELEASE_ENV not in os.environ
    assert server.build_app == original
    assert ran == [("vllm", ["vllm", "serve", "model", "--grpc"])]


@pytest.mark.parametrize(
    "endpoint_plugins", [True, False], ids=["vllm-serve", "older-vllm"]
)
@pytest.mark.parametrize(
    "flag, rust_front_end, refusal",
    [
        ("--grpc", False, "--grpc is set"),
        ("--headless", False, "--headless or --api-server-count 0"),
        ("--api-server-count=0", False, "--headless or --api-server-count 0"),
        (None, True, "VLLM_USE_RUST_FRONTEND is set"),
    ],
    ids=["grpc", "headless", "no-api-server", "rust-front-end"],
)
def test_serve_refuses_a_launch_that_runs_no_api_server_for_the_hooks(
    hook_socket: str,
    monkeypatch: pytest.MonkeyPatch,
    endpoint_plugins: bool,
    flag: str | None,
    rust_front_end: bool,
    refusal: str,
) -> None:
    _, ran = fake_vllm(monkeypatch, endpoint_plugins=endpoint_plugins)
    if rust_front_end:
        monkeypatch.setattr(
            sys.modules["vllm.envs"], "VLLM_USE_RUST_FRONTEND", True, raising=False
        )
    argv = ["model", "--enable-sleep-mode", *([flag] if flag else [])]

    with pytest.raises(snapshot.SnapshotError, match=refusal):
        vllm_adapter.serve(argv)

    assert ran == []
    assert engine_marker(hook_socket) == "vllm"


def test_serve_refuses_an_unknown_release_before_vllm_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ran = fake_vllm(monkeypatch, endpoint_plugins=True)
    release: Any = "weights"

    with pytest.raises(ValueError, match="release must be one of"):
        vllm_adapter.serve(["model"], release=release)

    assert ran == []


@pytest.mark.usefixtures("hook_socket")
def test_serve_wraps_an_older_vllm_and_runs_its_api_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, ran = fake_vllm(monkeypatch, endpoint_plugins=False)
    original = server.build_app

    vllm_adapter.serve(["serve-args"])

    assert server.build_app != original
    assert server.calls[0] == ("cli_env_setup",)
    assert ("parse_args", ["serve-args"]) in server.calls
    assert ("validate", server.parsed) in server.calls
    # The positional model wins over --model, as in `vllm serve`.
    assert server.parsed.model == "from-tag"
    assert ran == [("uvloop.run", ("run_server", server.parsed))]
    assert "VLLM_PLUGINS" not in os.environ


@unix_only
async def test_the_wrapped_older_vllm_gates_and_serves_the_hooks(
    hook_socket: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _ = fake_vllm(monkeypatch, endpoint_plugins=False)
    vllm_adapter._install(server, EndpointPlugin(KV))

    app = server.build_app("args", model_config="config")
    client = FakeClient()
    await server.init_app_state(client, app.state, SimpleNamespace(), ("generate",))
    try:
        status, _ = await asyncio.to_thread(
            call, hook_socket, "GET", "/v1/snapshot/ready"
        )
    finally:
        await app.state.baseten_bdn_snapshot_hooks.close()

    assert status == 204
    assert server.calls == [
        ("build_app", ("args",), {"model_config": "config"}),
        ("init_app_state", (client, app.state, SimpleNamespace(), ("generate",)), {}),
    ]
    assert app.middleware_stack is None
    assert app.middleware == [
        (GateMiddleware, {"gate": app.state.baseten_bdn_snapshot_gate})
    ]


@pytest.mark.usefixtures("hook_socket")
def test_python_m_runs_serve_with_the_process_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ran = fake_vllm(monkeypatch, endpoint_plugins=True)
    monkeypatch.setattr(sys, "argv", ["vllm.py", "model", "--port", "8000"])

    with warnings.catch_warnings():
        # The module is already imported here, which runpy warns about.
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("baseten.bdn.snapshot.adapters.vllm", run_name="__main__")

    assert ran == [("vllm", ["vllm", "serve", "model", "--port", "8000"])]
    assert os.environ[RELEASE_ENV] == "kv_cache"


def test_the_package_declares_the_vllm_endpoint_plugin() -> None:
    (entry_point,) = [
        e for e in entry_points(group="vllm.endpoint_plugins") if e.name == PLUGIN_NAME
    ]

    assert entry_point.load() is _vllm.plugin


def test_installed_plugin_names_leave_out_endpoint_plugins_and_other_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def distribution(*entries: tuple[str, str]) -> SimpleNamespace:
        return SimpleNamespace(
            entry_points=[SimpleNamespace(group=g, name=n) for g, n in entries]
        )

    monkeypatch.setattr(
        vllm_adapter,
        "distributions",
        lambda: [
            distribution(("vllm.general_plugins", "lora"), ("console_scripts", "tool")),
            distribution(("vllm.endpoint_plugins", "other_endpoint")),
            distribution(
                ("vllm.platform_plugins", "tpu"), ("vllm.general_plugins", "lora")
            ),
        ],
    )

    assert vllm_adapter._installed_plugin_names() == ["lora", "tpu"]


def test_configure_logging_shows_info_lines_only_where_nothing_else_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setattr(logger, "level", logging.NOTSET)

    configure_logging()
    configure_logging()

    assert len(logger.handlers) == 1
    assert logger.level == logging.INFO
    assert not logger.propagate

    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(root, "handlers", [logging.NullHandler()])
    configure_logging()
    assert logger.handlers == []


# Stands in for vLLM in the child that start() runs: it answers /health and
# echoes what it was started with, and serves a 503 and an event stream.
FAKE_VLLM = r"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

argv = sys.argv[1:]
for index, arg in enumerate(argv):
    if arg == "--port":
        port = int(argv[index + 1])
    elif arg.startswith("--port="):
        port = int(arg.split("=", 1)[1])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send(200, "application/json", b"")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/v1/echo":
            self.send(200, "application/json", json.dumps({"argv": argv, "body": body}).encode())
        elif self.path == "/v1/busy":
            self.send(503, "application/json", b'{"error": "pausing"}', {"retry-after": "1"})
        else:
            self.send(200, "text/event-stream", b"data: 1\n\ndata: 2\n\n")

    def send(self, status, content_type, payload, headers={}):
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


time.sleep(0.2)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.fixture
def start_fake_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Any]:
    monkeypatch.setattr(
        _launch,
        "_child_command",
        lambda engine, release, argv: [sys.executable, "-c", FAKE_VLLM, release, *argv],
    )
    monkeypatch.setattr(_launch, "HEALTH_POLL_SEC", 0.05)
    servers: list[vllm_adapter.Server] = []

    def start(*args: Any, **kwargs: Any) -> vllm_adapter.Server:
        server = vllm_adapter.start(*args, **kwargs)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.close()


async def test_start_runs_vllm_with_the_release_and_forwards_requests(
    start_fake_vllm: Any,
) -> None:
    server = start_fake_vllm(
        "/models/qwen --enable-sleep-mode", release="weights,kv_cache"
    )
    port = server.url.rsplit(":", 1)[1]

    response = await server.forward("/v1/echo", {"prompt": "hi"})

    assert server.running
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert json.loads(bytes(response.body)) == {
        "argv": [
            "weights,kv_cache",
            "/models/qwen",
            "--enable-sleep-mode",
            "--port",
            port,
        ],
        "body": {"prompt": "hi"},
    }
    server.close()
    assert not server.running


async def test_start_keeps_the_port_the_arguments_give(start_fake_vllm: Any) -> None:
    port = str(_launch._free_port())

    server = start_fake_vllm(["/models/qwen", f"--port={port}"])
    response = await server.forward("/v1/echo", {})

    assert server.url == f"http://127.0.0.1:{port}"
    assert json.loads(bytes(response.body))["argv"] == [
        "kv_cache",
        "/models/qwen",
        f"--port={port}",
    ]


async def test_forward_passes_a_503_and_its_retry_after_on(
    start_fake_vllm: Any,
) -> None:
    server = start_fake_vllm("/models/qwen")

    response = await server.forward("/v1/busy", {})

    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert json.loads(bytes(response.body)) == {"error": "pausing"}


async def test_forward_streams_an_event_stream(start_fake_vllm: Any) -> None:
    server = start_fake_vllm("/models/qwen")

    response = await server.forward("/v1/chat/completions", {"stream": True})
    chunks = [chunk async for chunk in response.body_iterator]
    await response.background()

    assert response.media_type == "text/event-stream"
    assert b"".join(chunks) == b"data: 1\n\ndata: 2\n\n"


def test_start_raises_when_vllm_exits_before_it_is_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _launch,
        "_child_command",
        lambda engine, release, argv: [sys.executable, "-c", "import sys; sys.exit(3)"],
    )

    with pytest.raises(RuntimeError, match="exited with code 3"):
        vllm_adapter.start("/models/qwen")


@pytest.mark.parametrize(
    ("args", "release"),
    [("/models/qwen", "weights"), ("/models/qwen --host 10.0.0.7", "kv_cache")],
    ids=["unknown-release", "unreachable-host"],
)
def test_start_refuses_before_it_starts_vllm(
    monkeypatch: pytest.MonkeyPatch, args: str, release: Any
) -> None:
    def no_child(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("start() ran a child process")

    monkeypatch.setattr(_launch.subprocess, "Popen", no_child)

    with pytest.raises(ValueError):
        vllm_adapter.start(args, release=release)


def test_the_child_runs_serve_with_the_release_and_the_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[tuple[list[str], str]] = []
    monkeypatch.setattr(
        vllm_adapter,
        "serve",
        lambda argv, *, release: served.append((list(argv), release)),
    )
    command = _launch._child_command(
        "vllm", "weights,kv_cache", ["/models/qwen", "--port", "8000"]
    )
    assert command[:4] == [sys.executable, "-m", _launch._CHILD_MODULE, "vllm"]
    monkeypatch.setattr(sys, "argv", [command[2], *command[3:]])

    runpy.run_module(_launch._CHILD_MODULE, run_name="__main__")

    assert served == [(["/models/qwen", "--port", "8000"], "weights,kv_cache")]


class RecordingRelease(CustomRelease):
    """A release passed by class, as a server passes its own. The plugin
    creates it, so what it records is kept on the class."""

    calls: ClassVar[list[Any]] = []

    def check(self, vllm_config: Any, args: Any) -> None:
        self.calls.append(("check", vllm_config.model_config.model))
        if getattr(args, "refuse", False):
            raise snapshot.SnapshotError("this release cannot pause the server")

    async def release(self, client: Any) -> None:
        self.calls.append(
            ("release", client.calls[:], round(snapshot.pause_time_left()))
        )

    async def restore(self, client: Any) -> None:
        self.calls.append(("restore",))


RECORDING_RELEASE_PATH = "tests.test_snapshot_vllm:RecordingRelease"


@pytest.fixture
def recording_release() -> Iterator[list[Any]]:
    RecordingRelease.calls = []
    yield RecordingRelease.calls


@unix_only
async def test_a_custom_release_frees_and_restores_memory_itself(
    hook_socket: str, monkeypatch: pytest.MonkeyPatch, recording_release: list[Any]
) -> None:
    monkeypatch.setenv("SNAPSHOT_HOOK_TIMEOUT_SECS", "30")
    # Without sleep mode, which only the built-in releases need.
    client = FakeClient(enable_sleep_mode=False)
    state = gated_state()
    await EndpointPlugin(RecordingRelease).init_state(
        client, state, SimpleNamespace(api_server_count=1)
    )
    try:
        status, body = await post(hook_socket, "/v1/snapshot/pause")
        assert status == 200
        assert [phase["phase"] for phase in body["phases"]] == [
            "wait_idle",
            "reset_prefix_cache",
            "reset_mm_cache",
            "reset_encoder_cache",
            "release",
            "pause",
        ]
        assert state.baseten_bdn_snapshot_gate.closed

        status, body = await post(hook_socket, "/v1/snapshot/resume")
        assert status == 200
        assert [phase["phase"] for phase in body["phases"]] == [
            "restore",
            "resume_admissions",
            "resume",
        ]
        assert not state.baseten_bdn_snapshot_gate.closed
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    caches = ["reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"]
    assert recording_release == [
        ("check", "/models/qwen"),
        ("release", caches, 30),
        ("restore",),
    ]
    assert client.calls == caches


@unix_only
async def test_a_custom_release_is_not_called_when_the_prefix_cache_stays(
    hook_socket: str, recording_release: list[Any]
) -> None:
    client = FakeClient()
    client.prefix_cache_resets = False
    state = gated_state()
    await EndpointPlugin(RecordingRelease).init_state(
        client, state, SimpleNamespace(api_server_count=1)
    )
    try:
        status, body = await post(hook_socket, "/v1/snapshot/pause")
    finally:
        await state.baseten_bdn_snapshot_hooks.close()

    assert status == 500
    assert "did not reset its prefix cache" in json.dumps(body)
    assert recording_release == [("check", "/models/qwen")]


@pytest.mark.parametrize(
    "args, message",
    [
        ({"refuse": True}, "this release cannot pause the server"),
        ({"api_server_count": 2}, "--api-server-count is 2"),
    ],
)
@unix_only
async def test_a_custom_release_stops_a_server_it_cannot_pause(
    hook_socket: str,
    recording_release: list[Any],
    args: dict[str, Any],
    message: str,
) -> None:
    state = gated_state()

    with pytest.raises(snapshot.SnapshotError, match=message):
        await EndpointPlugin(RecordingRelease).init_state(
            FakeClient(), state, SimpleNamespace(**{"api_server_count": 1, **args})
        )

    assert not hasattr(state, "baseten_bdn_snapshot_hooks")
    assert not os.path.exists(hook_socket)


def test_the_plugin_creates_the_custom_release_serve_chose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RELEASE_ENV, RECORDING_RELEASE_PATH)

    assert plugin().release is RecordingRelease


def test_the_plugin_refuses_a_path_that_names_no_custom_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RELEASE_ENV, "tests.test_snapshot_vllm:FakeClient")

    with pytest.raises(snapshot.SnapshotError, match="not a CustomRelease"):
        plugin()


@pytest.mark.usefixtures("hook_socket")
def test_serve_passes_a_custom_release_to_vllm_by_its_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ran = fake_vllm(monkeypatch, endpoint_plugins=True)

    vllm_adapter.serve(["model"], release=RecordingRelease)

    assert ran == [("vllm", ["vllm", "serve", "model"])]
    assert os.environ[RELEASE_ENV] == RECORDING_RELEASE_PATH


def local_release() -> type[CustomRelease]:
    class Local(CustomRelease):
        pass

    return Local


def built_release(name: str) -> type[CustomRelease]:
    return type(name, (CustomRelease,), {})


# Its path names a class this module does not have.
RenamedRelease = built_release("Built")


@pytest.mark.parametrize(
    "release, message",
    [
        (dict, "CustomRelease subclass"),
        (local_release(), "under its own name"),
        (RenamedRelease, "under its own name"),
        # Its path imports the RecordingRelease above, another class.
        (built_release("RecordingRelease"), "under its own name"),
    ],
    ids=["not-a-release", "local-class", "renamed-class", "shadowed-class"],
)
def test_serve_refuses_a_release_class_vllm_cannot_import(
    monkeypatch: pytest.MonkeyPatch, release: Any, message: str
) -> None:
    _, ran = fake_vllm(monkeypatch, endpoint_plugins=True)

    with pytest.raises(TypeError, match=message):
        vllm_adapter.serve(["model"], release=release)

    assert ran == []


async def test_start_runs_vllm_with_a_custom_release(start_fake_vllm: Any) -> None:
    server = start_fake_vllm("/models/qwen", release=RecordingRelease)

    response = await server.forward("/v1/echo", {})

    assert json.loads(bytes(response.body))["argv"][0] == RECORDING_RELEASE_PATH


def test_start_refuses_a_release_class_in_main(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_child(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("start() ran a child process")

    monkeypatch.setattr(_launch.subprocess, "Popen", no_child)
    release = type("InMain", (CustomRelease,), {"__module__": "__main__"})
    monkeypatch.setattr(sys.modules["__main__"], "InMain", release, raising=False)

    with pytest.raises(TypeError, match="vLLM's process does not run"):
        vllm_adapter.start("/models/qwen", release=release)


def test_the_child_runs_serve_with_a_custom_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[tuple[list[str], Any]] = []
    monkeypatch.setattr(
        vllm_adapter,
        "serve",
        lambda argv, *, release: served.append((list(argv), release)),
    )
    command = _launch._child_command("vllm", RECORDING_RELEASE_PATH, ["/models/qwen"])
    monkeypatch.setattr(sys, "argv", [command[2], *command[3:]])

    runpy.run_module(_launch._CHILD_MODULE, run_name="__main__")

    assert served == [(["/models/qwen"], RecordingRelease)]
