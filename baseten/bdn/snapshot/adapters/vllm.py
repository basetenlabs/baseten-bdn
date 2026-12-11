"""Runs stock vLLM with Baseten's snapshot hooks.

A custom server that starts vLLM with ``vllm serve <arguments>`` passes the
same arguments to this module instead::

    python -m baseten.bdn.snapshot.adapters.vllm Qwen/Qwen3-8B --enable-sleep-mode

or calls :func:`serve` from a start script, to choose what pause releases::

    import sys

    from baseten.bdn.snapshot.adapters import vllm

    if __name__ == "__main__":
        vllm.serve(sys.argv[1:], release="weights,kv_cache")

A truss model starts vLLM from ``load()`` with :func:`start` and passes its
requests on with :meth:`Server.forward`::

    from baseten.bdn.snapshot.adapters import vllm


    class Model:
        def load(self):
            self.vllm = vllm.start("Qwen/Qwen3-8B --enable-sleep-mode")

        async def predict(self, request):
            return await self.vllm.forward("/v1/chat/completions", request)

Pause turns new requests away with 503, waits for the running ones, and frees
vLLM's KV cache, and its weights too with ``release="weights,kv_cache"``.
Resume brings that memory back, reloading the weights from the model's files,
and lets requests in again.
"""

from __future__ import annotations

import importlib
import os
import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from importlib.metadata import distributions
from typing import TYPE_CHECKING, Any

import httpx

from baseten.bdn.snapshot._hooks import SOCKET_ENV
from baseten.bdn.snapshot._server import logger
from baseten.bdn.snapshot.adapters._engine import (
    RELEASE_ENV,
    Release,
    configure_logging,
    release_tags,
)
from baseten.bdn.snapshot.adapters._vllm import (
    PLUGIN_NAME,
    EndpointPlugin,
    check_launch,
)

if TYPE_CHECKING:
    from starlette.responses import Response

__all__ = ["Server", "serve", "start"]

_PLUGINS_ENV = "VLLM_PLUGINS"
_PLUGIN_GROUP_PREFIX = "vllm."
_ENDPOINT_PLUGIN_GROUP = "vllm.endpoint_plugins"
_CHILD_MODULE = "baseten.bdn.snapshot.adapters._vllm_child"
_LOOPBACK = "127.0.0.1"
_REACHABLE_HOSTS = ("", "0.0.0.0", "::", "127.0.0.1", "localhost")
_PASSED_HEADERS = ("retry-after",)
HEALTH_POLL_SEC = 0.5
HEALTH_TIMEOUT_SEC = 2.0
STOP_TIMEOUT_SEC = 30.0


def serve(argv: Sequence[str] | None = None, *, release: Release = "kv_cache") -> None:
    """Runs ``vllm serve`` with ``argv`` and serves the snapshot hooks.

    Args:
        argv: The arguments of ``vllm serve``, by default this process's own.
        release: What pause frees: ``"kv_cache"``, or ``"weights,kv_cache"``
            to free the weights too. Resume then reloads the weights from the
            model's files, so it takes longer.

    vLLM needs ``--enable-sleep-mode``. A server the hooks cannot serve, such
    as one without that flag, with more than one API server or in gRPC mode,
    stops with an error before it listens. Where the container has no
    ``SNAPSHOT_SERVER_SOCKET``, as with GPU snapshots off or outside Baseten,
    the server runs as ``vllm serve`` would. Supports vLLM 0.17.0 and later.

    Raises:
        ValueError: ``release`` is not one of the two values.
        baseten.bdn.snapshot.SnapshotError: The hooks cannot be served.
    """
    tags = release_tags(release)
    args = list(sys.argv[1:] if argv is None else argv)
    configure_logging()
    if not os.environ.get(SOCKET_ENV):
        logger.info(
            "%s is not set, so vLLM runs without the snapshot hooks", SOCKET_ENV
        )
        _run_vllm_serve(args)
        return
    if _has_endpoint_plugins():
        os.environ[RELEASE_ENV] = release
        _list_plugin()
        _check_before_dispatch()
        _run_vllm_serve(args)
    else:
        _run_api_server(args, EndpointPlugin(tags))


def start(args: str | Sequence[str], *, release: Release = "kv_cache") -> Server:
    """Starts vLLM with the snapshot hooks in a child process, as :func:`serve`
    runs it, and returns once vLLM answers ``/health``.

    This is for a truss model, whose ``load()`` cannot run the server itself.
    The model passes requests on with :meth:`Server.forward`. It must not use
    the GPU itself, since pause frees only vLLM's memory.

    Args:
        args: The arguments of ``vllm serve``, as one string or a list. Without
            ``--port``, vLLM gets a free port.
        release: What pause frees, as for :func:`serve`.

    Raises:
        ValueError: ``release`` is not one of the two values, or ``--host``
            names an address other than this machine's.
        RuntimeError: vLLM exited before it answered ``/health``, for example
            because the hooks cannot be served. vLLM's log says why.
    """
    release_tags(release)
    argv = shlex.split(args) if isinstance(args, str) else list(args)
    host = _option(argv, "--host")
    if host is not None and host not in _REACHABLE_HOSTS:
        raise ValueError(
            f"--host {host}: start() reaches vLLM on {_LOOPBACK}, so leave --host out"
        )
    port = _option(argv, "--port")
    if port is None:
        port = str(_free_port())
        argv += ["--port", port]
    configure_logging()
    url = f"http://{_LOOPBACK}:{port}"
    logger.info("starting vLLM on %s", url)
    started = time.monotonic()
    process = subprocess.Popen(_child_command(release, argv))
    server = Server(process, url)
    try:
        server.wait_until_healthy()
    except BaseException:
        server.close()
        raise
    logger.info("vLLM answered /health in %.1fs", time.monotonic() - started)
    return server


class Server:
    """A vLLM server that :func:`start` runs in a child process."""

    def __init__(self, process: subprocess.Popen[bytes], url: str) -> None:
        self.process = process
        self.url = url
        self._client: httpx.AsyncClient | None = None

    @property
    def running(self) -> bool:
        """False once vLLM has exited. A truss model's ``is_healthy()`` can
        return it."""
        return self.process.poll() is None

    def wait_until_healthy(self) -> None:
        with httpx.Client(timeout=HEALTH_TIMEOUT_SEC) as client:
            while True:
                code = self.process.poll()
                if code is not None:
                    raise RuntimeError(
                        f"vLLM exited with code {code} before it answered /health"
                    )
                try:
                    if client.get(f"{self.url}/health").status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(HEALTH_POLL_SEC)

    async def forward(self, path: str, body: Any) -> Response:
        """POSTs ``body`` as JSON to ``path`` on vLLM and returns vLLM's answer
        as a response that a truss model can return: the status, the body, the
        content type and ``retry-after``. A request that arrives while a pause
        is in progress gets vLLM's 503, and an event stream, as for
        ``"stream": true``, is passed on as it arrives. Needs Starlette, which
        truss installs."""
        from starlette.background import BackgroundTask
        from starlette.responses import Response, StreamingResponse

        if self._client is None:
            # Without idle connections, none is open when the container is frozen.
            self._client = httpx.AsyncClient(
                base_url=self.url,
                timeout=None,
                limits=httpx.Limits(max_keepalive_connections=0),
            )
        request = self._client.build_request("POST", path, json=body)
        response = await self._client.send(request, stream=True)
        media_type = response.headers.get("content-type")
        headers = {
            name: response.headers[name]
            for name in _PASSED_HEADERS
            if name in response.headers
        }
        if media_type is not None and media_type.startswith("text/event-stream"):
            return StreamingResponse(
                response.aiter_raw(),
                status_code=response.status_code,
                media_type=media_type,
                headers=headers,
                background=BackgroundTask(response.aclose),
            )
        try:
            content = await response.aread()
        finally:
            await response.aclose()
        return Response(
            content,
            status_code=response.status_code,
            media_type=media_type,
            headers=headers,
        )

    def close(self) -> None:
        """Stops vLLM, and kills it if it has not exited after
        STOP_TIMEOUT_SEC."""
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(STOP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _child_command(release: Release, argv: list[str]) -> list[str]:
    return [sys.executable, "-m", _CHILD_MODULE, release, *argv]


def _option(argv: list[str], name: str) -> str | None:
    """The last value given for ``name``, as ``name value`` or ``name=value``,
    as argparse reads it."""
    value = None
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            value = argv[index + 1]
        elif arg.startswith(f"{name}="):
            value = arg.split("=", 1)[1]
    return value


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((_LOOPBACK, 0))
        return probe.getsockname()[1]


def _has_endpoint_plugins() -> bool:
    """True when this vLLM loads ``vllm.endpoint_plugins`` itself, from 0.26.0."""
    return hasattr(importlib.import_module("vllm.plugins"), "load_endpoint_plugins")


def _list_plugin() -> None:
    """Names the plugin in ``VLLM_PLUGINS``, which vLLM needs to load it.

    Unset, vLLM loads every installed plugin but no endpoint plugin. Once set,
    it loads only the plugins it names, in every group (``load_plugins_by_group``
    in vllm/plugins/__init__.py). So an unset list becomes every installed
    plugin plus this one, and the others keep loading."""
    current = os.environ.get(_PLUGINS_ENV)
    names = _installed_plugin_names() if current is None else current.split(",")
    if PLUGIN_NAME not in names:
        names.append(PLUGIN_NAME)
    os.environ[_PLUGINS_ENV] = ",".join(name for name in names if name)


def _installed_plugin_names() -> list[str]:
    names: dict[str, None] = {}
    for distribution in distributions():
        for entry_point in distribution.entry_points:
            if (
                entry_point.group.startswith(_PLUGIN_GROUP_PREFIX)
                and entry_point.group != _ENDPOINT_PLUGIN_GROUP
            ):
                names[entry_point.name] = None
    return list(names)


def _check_before_dispatch() -> None:
    """Wraps ``ServeSubcommand.cmd``, which ``vllm serve`` calls with its parsed
    arguments (v0.26.0 and v0.35.0 vllm/entrypoints/cli/main.py), to run
    :func:`check_launch` before vLLM starts a server."""
    command_module = importlib.import_module("vllm.entrypoints.cli.serve")
    command = command_module.ServeSubcommand.cmd

    def checked(args: Any) -> None:
        check_launch(args)
        command(args)

    command_module.ServeSubcommand.cmd = staticmethod(checked)


def _run_vllm_serve(args: list[str]) -> None:
    cli = importlib.import_module("vllm.entrypoints.cli.main")
    sys.argv = ["vllm", "serve", *args]
    cli.main()


def _run_api_server(args: list[str], plugin: EndpointPlugin) -> None:
    """Runs the API server as the ``__main__`` block of
    vllm/entrypoints/openai/api_server.py does (v0.17.0 :533-545, v0.22.1
    :706-718), with the plugin wrapped around ``build_app`` and
    ``init_app_state``. It runs one API server in this process, as ``vllm
    serve`` does unless ``--api-server-count`` or ``--data-parallel-size``
    asks for more."""
    uvloop = importlib.import_module("uvloop")
    api_server = importlib.import_module("vllm.entrypoints.openai.api_server")
    _install(api_server, plugin)
    api_server.cli_env_setup()
    parser = api_server.make_arg_parser(
        api_server.FlexibleArgumentParser(
            description="vLLM OpenAI-compatible API server"
        )
    )
    parsed = parser.parse_args(args)
    check_launch(parsed)
    api_server.validate_parsed_serve_args(parsed)
    # `vllm serve` takes the model as a positional argument and copies it to `model`.
    if getattr(parsed, "model_tag", None) is not None:
        parsed.model = parsed.model_tag
    uvloop.run(api_server.run_server(parsed))


def _install(api_server: Any, plugin: EndpointPlugin) -> None:
    """Wraps the module globals ``build_app`` and ``init_app_state``, which
    ``run_server_worker`` calls (v0.17.0 :498-499, v0.22.1 :593-594), to do
    what vLLM's endpoint plugin loader does from 0.26.0: ``attach_router``
    after ``build_app``, ``init_state`` after ``init_app_state``. Both pass
    their arguments through, since v0.19 added one to ``build_app``."""
    build_app = api_server.build_app
    init_app_state = api_server.init_app_state

    def build_app_with_hooks(*args: Any, **kwargs: Any) -> Any:
        app = build_app(*args, **kwargs)
        # vLLM's build_app has already built the middleware stack here
        # (model_hosting_container_standards does, in the vllm/vllm-openai
        # v0.17.0 image), and add_middleware then raises. Starlette builds it
        # again on the first request, with the gate in it.
        app.middleware_stack = None
        plugin.attach_router(app)
        return app

    async def init_app_state_with_hooks(
        engine_client: Any, state: Any, args: Any, *rest: Any, **kwargs: Any
    ) -> None:
        await init_app_state(engine_client, state, args, *rest, **kwargs)
        await plugin.init_state(engine_client, state, args)

    api_server.build_app = build_app_with_hooks
    api_server.init_app_state = init_app_state_with_hooks


if __name__ == "__main__":
    serve()
