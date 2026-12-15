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
and lets requests in again. A server that frees memory another way, such as by
dropping its GPU worker process, passes a :class:`CustomRelease` subclass as
``release``.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from importlib.metadata import distributions
from typing import Any

from baseten.bdn.snapshot._hooks import SOCKET_ENV
from baseten.bdn.snapshot._server import logger
from baseten.bdn.snapshot.adapters import _launch
from baseten.bdn.snapshot.adapters._engine import (
    RELEASE_ENV,
    Release,
    configure_logging,
    release_tags,
)
from baseten.bdn.snapshot.adapters._launch import Server
from baseten.bdn.snapshot.adapters._vllm import (
    PLUGIN_NAME,
    CustomRelease,
    EndpointPlugin,
    check_launch,
    custom_release_path,
)

__all__ = ["CustomRelease", "Server", "serve", "start"]

_PLUGINS_ENV = "VLLM_PLUGINS"
_PLUGIN_GROUP_PREFIX = "vllm."
_ENDPOINT_PLUGIN_GROUP = "vllm.endpoint_plugins"


def serve(
    argv: Sequence[str] | None = None,
    *,
    release: Release | type[CustomRelease] = "kv_cache",
) -> None:
    """Runs ``vllm serve`` with ``argv`` and serves the snapshot hooks.

    Args:
        argv: The arguments of ``vllm serve``, by default this process's own.
        release: What pause frees: ``"kv_cache"``, or ``"weights,kv_cache"``
            to free the weights too. Resume then reloads the weights from the
            model's files, so it takes longer. Or a :class:`CustomRelease`
            subclass, which frees and restores memory itself.

    The built-in releases need ``--enable-sleep-mode``. A server the hooks
    cannot serve, such as one without that flag, with more than one API server
    or in gRPC mode, stops with an error before it listens. Where the container has no
    ``SNAPSHOT_SERVER_SOCKET``, as with GPU snapshots off or outside Baseten,
    the server runs as ``vllm serve`` would. Supports vLLM 0.17.0 and later.

    Raises:
        ValueError: ``release`` is not one of the two values.
        TypeError: ``release`` is a class but not a :class:`CustomRelease`
            subclass defined at the top level of a module, under its own name.
        baseten.bdn.snapshot.SnapshotError: The hooks cannot be served.
    """
    chosen = _chosen_release(release)
    args = list(sys.argv[1:] if argv is None else argv)
    configure_logging()
    if not os.environ.get(SOCKET_ENV):
        logger.info(
            "%s is not set, so vLLM runs without the snapshot hooks", SOCKET_ENV
        )
        _run_vllm_serve(args)
        return
    if _has_endpoint_plugins():
        os.environ[RELEASE_ENV] = _release_value(release)
        _list_plugin()
        _check_before_dispatch()
        _run_vllm_serve(args)
    else:
        _run_api_server(args, EndpointPlugin(chosen))


def start(
    args: str | Sequence[str], *, release: Release | type[CustomRelease] = "kv_cache"
) -> Server:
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
        TypeError: ``release`` is a class but not a :class:`CustomRelease`
            subclass defined at the top level of a module other than
            ``__main__``, under its own name.
        RuntimeError: vLLM exited before it answered ``/health``, for example
            because the hooks cannot be served. vLLM's log says why.
    """
    value = _release_value(release)
    if value.startswith("__main__:"):
        raise TypeError(
            f"{value} is defined in __main__, which vLLM's process does not run: "
            "move the release class to a module"
        )
    return _launch.start("vllm", args, value)


def _chosen_release(
    release: Release | type[CustomRelease],
) -> tuple[str, ...] | type[CustomRelease]:
    if isinstance(release, str):
        return release_tags(release)
    custom_release_path(release)
    return release


def _release_value(release: Release | type[CustomRelease]) -> str:
    """The release as RELEASE_ENV and the child's arguments carry it."""
    if isinstance(release, str):
        release_tags(release)
        return release
    return custom_release_path(release)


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
