from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable
from typing import Any, Literal, Protocol, TypeVar

from baseten.bdn.snapshot._hooks import SOCKET_ENV
from baseten.bdn.snapshot._server import SnapshotError, logger, run_phase

T = TypeVar("T")

Release = Literal["kv_cache", "weights,kv_cache"]
Tags = tuple[str, ...]
RELEASES: dict[str, Tags] = {
    "kv_cache": ("kv_cache",),
    "weights,kv_cache": ("weights", "kv_cache"),
}

# The release serve() chose, which it sets for the server it starts and that
# server's child processes inherit. The plugins act only where it is set, so
# installing this package turns nothing on. Not a setting.
RELEASE_ENV = "_BASETEN_BDN_SNAPSHOT_RELEASE"

# How often pause checks whether the running requests have finished.
IDLE_POLL_SEC = 0.05
# How often a pause that waits for running requests logs how many are left.
IDLE_LOG_SEC = 10.0


def release_tags(release: str) -> Tags:
    if release not in RELEASES:
        raise ValueError(f"release must be one of {sorted(RELEASES)}, got {release!r}")
    return RELEASES[release]


def release_from_env() -> Tags | None:
    """The release serve() chose, or None for a server it did not start."""
    value = os.environ.get(RELEASE_ENV)
    if value is None:
        return None
    try:
        return release_tags(value)
    except ValueError as error:
        raise SnapshotError(f"{RELEASE_ENV}: {error}") from None


class Engine(Protocol):
    """What pause and resume need from one inference engine."""

    def in_flight(self) -> int:
        """The requests the server has accepted and not finished."""
        ...

    async def stop_admissions(self) -> None:
        """New requests get 503; running ones are left alone."""
        ...

    async def resume_admissions(self) -> None:
        """New requests are let in again."""
        ...

    async def release_memory(self, tags: Tags) -> None:
        """Frees the GPU memory ``tags`` names, so the capture leaves it out."""
        ...

    async def restore_memory(self, tags: Tags) -> None:
        """Brings that memory back and lets the scheduler run again."""
        ...

    def model_location(self) -> str:
        """Where the model's files are, which a weights reload reads."""
        ...


class EngineHooks:
    """The pause and resume an adapter serves, given its engine and release."""

    def __init__(self, engine: Engine, tags: Tags) -> None:
        self.engine = engine
        self.tags = tags

    async def pause(self) -> None:
        await self.engine.stop_admissions()
        # No bound of its own: the supervisor's pause deadline ends a pause
        # that never goes idle.
        await step("wait_idle", wait_until_idle(self.engine))
        await self.engine.release_memory(self.tags)
        if "weights" in self.tags:
            logger.info(
                "released the weights; resume reloads them from %s",
                self.engine.model_location(),
            )

    async def resume(self) -> None:
        await self.engine.restore_memory(self.tags)
        await step("resume_admissions", self.engine.resume_admissions())


async def wait_until_idle(engine: Engine) -> None:
    """Logs the running requests when it starts to wait and every
    ``IDLE_LOG_SEC``, so a pause that a long stream holds past the
    supervisor's deadline says why."""
    next_log = time.monotonic()
    while running := engine.in_flight():
        if time.monotonic() >= next_log:
            logger.info("pause waits for running requests running=%d", running)
            next_log += IDLE_LOG_SEC
        await asyncio.sleep(IDLE_POLL_SEC)


async def step(name: str, awaitable: Awaitable[T]) -> T:
    """Awaits one step of pause or resume, logs its start and end, and reports
    it to the supervisor as a phase. The start line names a step that hangs."""
    logger.info("engine phase started phase=%s", name)
    started = time.monotonic()
    outcome = "failed"
    try:
        result = await run_phase(name, awaitable)
        outcome = "succeeded"
        return result
    except asyncio.CancelledError:
        outcome = "aborted"
        raise
    finally:
        logger.info(
            "engine phase ended phase=%s outcome=%s elapsed_sec=%.3f",
            name,
            outcome,
            time.monotonic() - started,
        )


def mark_engine(name: str) -> None:
    """Writes the engine's name next to the hook socket, so Baseten can tell
    which engine serves the hooks. Best effort: a failed write is logged and
    the hooks still run."""
    socket_path = os.environ.get(SOCKET_ENV)
    if not socket_path or not os.path.isabs(socket_path):
        return
    path = f"{socket_path}.engine"
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as marker:
            marker.write(name)
        os.replace(temporary, path)
    except OSError as error:
        logger.warning("cannot write %s: %s", path, error)


def configure_logging() -> None:
    """Shows the adapter's own lines in a server that configures no logging
    for them. vLLM configures only its own loggers, so without this Python
    shows the adapter's warnings and errors and drops the rest."""
    if logger.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def responses_of(state: Any) -> Any:
    """The app's Responses API object, whose background generations count as
    running, or None when the server has none."""
    responses = getattr(state, "openai_serving_responses", None)
    if responses is not None and not isinstance(
        getattr(responses, "background_tasks", None), dict
    ):
        raise SnapshotError(
            "the server's Responses API object has no background_tasks dict, so "
            "pause cannot wait for background generations"
        )
    return responses
