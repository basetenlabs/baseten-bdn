"""Runs stock SGLang with Baseten's snapshot hooks.

A custom server that starts SGLang with ``sglang serve <arguments>`` passes the
same arguments to this module instead::

    python -m baseten.bdn.snapshot.adapters.sglang --model-path Qwen/Qwen3-8B --enable-memory-saver

or calls :func:`serve` from a start script, to choose what pause releases::

    import sys

    from baseten.bdn.snapshot.adapters import sglang

    if __name__ == "__main__":
        sglang.serve(sys.argv[1:], release="weights,kv_cache")

A truss model starts SGLang from ``load()`` with :func:`start` and passes its
requests on with :meth:`Server.forward`::

    from baseten.bdn.snapshot.adapters import sglang


    class Model:
        def load(self):
            self.sglang = sglang.start("--model-path Qwen/Qwen3-8B --enable-memory-saver")

        async def predict(self, request):
            return await self.sglang.forward("/v1/chat/completions", request)

Pause turns new requests away with 503, waits for the running ones, and frees
SGLang's KV cache, and its weights too with ``release="weights,kv_cache"``.
Resume brings that memory back, reloading the weights from the model's files,
and lets requests in again.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence

from baseten.bdn.snapshot._hooks import SOCKET_ENV
from baseten.bdn.snapshot._server import SnapshotError, logger
from baseten.bdn.snapshot.adapters import _launch
from baseten.bdn.snapshot.adapters._engine import (
    RELEASE_ENV,
    Release,
    configure_logging,
    release_tags,
)
from baseten.bdn.snapshot.adapters._launch import Server
from baseten.bdn.snapshot.adapters._sglang import PLUGIN_NAME

__all__ = ["Server", "serve", "start"]

_PLUGINS_ENV = "SGLANG_PLUGINS"


def serve(argv: Sequence[str] | None = None, *, release: Release = "kv_cache") -> None:
    """Runs ``sglang serve`` with ``argv`` and serves the snapshot hooks.

    Args:
        argv: The arguments of ``sglang serve``, by default this process's own.
        release: What pause frees: ``"kv_cache"``, or ``"weights,kv_cache"``
            to free the weights too. Resume then reloads the weights from the
            model's files, so it takes longer.

    SGLang needs ``--enable-memory-saver``. A server the hooks cannot serve,
    such as one without that flag or in gRPC mode, stops with an error before
    it listens. Where the container has no ``SNAPSHOT_SERVER_SOCKET``, as with
    GPU snapshots off or outside Baseten, the server runs as ``sglang serve``
    would. Supports SGLang 0.5.11 and later, serving a language model over
    HTTP.

    Raises:
        ValueError: ``release`` is not one of the two values.
        baseten.bdn.snapshot.SnapshotError: The hooks cannot be served, or this
            SGLang is older than 0.5.11.
    """
    release_tags(release)
    args = list(sys.argv[1:] if argv is None else argv)
    configure_logging()
    if not _has_plugins():
        raise SnapshotError(
            "the snapshot hooks need SGLang 0.5.11 or later, the first release "
            "that loads plugins"
        )
    if os.environ.get(SOCKET_ENV):
        os.environ[RELEASE_ENV] = release
        _list_plugin()
    else:
        logger.info(
            "%s is not set, so SGLang runs without the snapshot hooks", SOCKET_ENV
        )
    cli = importlib.import_module("sglang.cli.main")
    sys.argv = ["sglang", "serve", *args]
    cli.main()


def start(args: str | Sequence[str], *, release: Release = "kv_cache") -> Server:
    """Starts SGLang with the snapshot hooks in a child process, as
    :func:`serve` runs it, and returns once SGLang answers ``/health``.

    This is for a truss model, whose ``load()`` cannot run the server itself.
    The model passes requests on with :meth:`Server.forward`. It must not use
    the GPU itself, since pause frees only SGLang's memory.

    Args:
        args: The arguments of ``sglang serve``, as one string or a list.
            Without ``--port``, SGLang gets a free port.
        release: What pause frees, as for :func:`serve`.

    Raises:
        ValueError: ``release`` is not one of the two values, or ``--host``
            names an address other than this machine's.
        RuntimeError: SGLang exited before it answered ``/health``, for
            example because the hooks cannot be served. SGLang's log says why.
    """
    release_tags(release)
    return _launch.start("sglang", args, release)


def _has_plugins() -> bool:
    """True when this SGLang loads ``sglang.srt.plugins``, from 0.5.11."""
    try:
        importlib.import_module("sglang.srt.plugins.hook_registry")
    except ImportError:
        return False
    return True


def _list_plugin() -> None:
    """Adds the plugin to a ``SGLANG_PLUGINS`` that lists plugins. Unset or
    empty, SGLang loads every installed plugin, and once it lists some, only
    those (``load_plugins_by_group`` in python/sglang/srt/plugins/__init__.py)."""
    names = [
        name.strip()
        for name in os.environ.get(_PLUGINS_ENV, "").split(",")
        if name.strip()
    ]
    if names and PLUGIN_NAME not in names:
        os.environ[_PLUGINS_ENV] = ",".join([*names, PLUGIN_NAME])


if __name__ == "__main__":
    serve()
