from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from baseten.bdn.hotload._client import SOCKET_BASE_URL


@dataclass
class CapturedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: Any


@dataclass
class Reply:
    """One scripted answer: an HTTP response, or an httpx error to raise."""

    status_code: int = 200
    body: Any = None
    error: httpx.HTTPError | None = None


@dataclass
class FakeTransport:
    """Scripted stand-in for the Hot Load daemon.

    Answers requests in order from ``replies`` and repeats the last one, so a
    single-reply script is a fixed response and a longer script drives retries.
    Every request is captured, including ones answered with an error.
    """

    replies: Sequence[Reply]
    requests: list[CapturedRequest] = field(default_factory=list)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        content = request.content
        self.requests.append(
            CapturedRequest(
                method=request.method,
                path=request.url.raw_path.decode("ascii"),
                headers=dict(request.headers),
                body=json.loads(content) if content else None,
            )
        )
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if reply.error is not None:
            raise reply.error
        if reply.body is None:
            return httpx.Response(reply.status_code)
        return httpx.Response(reply.status_code, json=reply.body)

    def sync_client(self) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(self._handle), base_url=SOCKET_BASE_URL
        )

    def async_client(self) -> httpx.AsyncClient:
        async def handle(request: httpx.Request) -> httpx.Response:
            return self._handle(request)

        return httpx.AsyncClient(
            transport=httpx.MockTransport(handle), base_url=SOCKET_BASE_URL
        )


@pytest.fixture
def hook_socket(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """SNAPSHOT_SERVER_SOCKET in a directory of its own, for an adapter's hooks."""
    if sys.platform == "win32":
        pytest.skip("the hooks listen on a Unix socket")
    # Short, because macOS holds 104 bytes in a Unix socket path.
    directory = tempfile.mkdtemp(prefix="bdn-adapter-", dir="/tmp")
    path = os.path.join(directory, "hooks.sock")
    monkeypatch.setenv("SNAPSHOT_SERVER_SOCKET", path)
    monkeypatch.delenv("SNAPSHOT_STARTUP_TARGET", raising=False)
    yield path
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def hotload_socket() -> Iterator[Path]:
    """Short Unix socket path in a directory of its own, for Hot Load tests."""
    if sys.platform == "win32":
        pytest.skip("Unix sockets require POSIX")
    # Short, because macOS holds 104 bytes in a Unix socket path.
    directory = tempfile.mkdtemp(prefix="bdn-hl-", dir="/tmp")
    try:
        yield Path(directory) / "hl.sock"
    finally:
        shutil.rmtree(directory, ignore_errors=True)
