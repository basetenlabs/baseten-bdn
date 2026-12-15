"""Runs an adapter's server in a child process, for a truss model whose
``load()`` cannot run the server itself."""

from __future__ import annotations

import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import httpx

from baseten.bdn.snapshot._server import logger
from baseten.bdn.snapshot.adapters._engine import configure_logging

if TYPE_CHECKING:
    from starlette.responses import Response

EngineName = Literal["vllm", "sglang"]
_DISPLAY_NAMES: dict[str, str] = {"vllm": "vLLM", "sglang": "SGLang"}
_CHILD_MODULE = "baseten.bdn.snapshot.adapters._child"
_LOOPBACK = "127.0.0.1"
_REACHABLE_HOSTS = ("", "0.0.0.0", "::", "127.0.0.1", "localhost")
_PASSED_HEADERS = ("retry-after",)
HEALTH_POLL_SEC = 0.5
HEALTH_TIMEOUT_SEC = 2.0
STOP_TIMEOUT_SEC = 30.0


def start(engine: EngineName, args: str | Sequence[str], release: str) -> Server:
    """Starts ``engine``'s server with the snapshot hooks in a child process,
    as the adapter's ``serve()`` runs it, and returns once it answers
    ``/health``. ``release`` is the release the adapter checked, as the child
    reads it. See ``vllm.start`` and ``sglang.start``."""
    name = _DISPLAY_NAMES[engine]
    argv = shlex.split(args) if isinstance(args, str) else list(args)
    host = _option(argv, "--host")
    if host is not None and host not in _REACHABLE_HOSTS:
        raise ValueError(
            f"--host {host}: start() reaches {name} on {_LOOPBACK}, so leave --host out"
        )
    port = _option(argv, "--port")
    if port is None:
        port = str(_free_port())
        argv += ["--port", port]
    configure_logging()
    url = f"http://{_LOOPBACK}:{port}"
    logger.info("starting %s on %s", name, url)
    started = time.monotonic()
    process = subprocess.Popen(_child_command(engine, release, argv))
    server = Server(process, url, name)
    try:
        server.wait_until_healthy()
    except BaseException:
        server.close()
        raise
    logger.info("%s answered /health in %.1fs", name, time.monotonic() - started)
    return server


class Server:
    """A server that ``vllm.start`` or ``sglang.start`` runs in a child
    process."""

    def __init__(self, process: subprocess.Popen[bytes], url: str, name: str) -> None:
        self.process = process
        self.url = url
        self.name = name
        self._client: httpx.AsyncClient | None = None

    @property
    def running(self) -> bool:
        """False once the server has exited. A truss model's ``is_healthy()``
        can return it."""
        return self.process.poll() is None

    def wait_until_healthy(self) -> None:
        with httpx.Client(timeout=HEALTH_TIMEOUT_SEC) as client:
            while True:
                code = self.process.poll()
                if code is not None:
                    raise RuntimeError(
                        f"{self.name} exited with code {code} before it answered /health"
                    )
                try:
                    if client.get(f"{self.url}/health").status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(HEALTH_POLL_SEC)

    async def forward(self, path: str, body: Any) -> Response:
        """POSTs ``body`` as JSON to ``path`` on the server and returns its
        answer as a response that a truss model can return: the status, the
        body, the content type and ``retry-after``. A request that arrives
        while a pause is in progress gets the server's 503, and an event
        stream, as for ``"stream": true``, is passed on as it arrives. Needs
        Starlette, which truss installs."""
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
        """Stops the server, and kills it if it has not exited after
        STOP_TIMEOUT_SEC."""
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(STOP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _child_command(engine: EngineName, release: str, argv: list[str]) -> list[str]:
    return [sys.executable, "-m", _CHILD_MODULE, engine, release, *argv]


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
