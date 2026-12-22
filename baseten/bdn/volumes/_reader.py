"""A forward-only binary stream over one file in a pinned volume version."""

from __future__ import annotations

import abc
import io
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Self

from baseten.bdn.volumes._manifest import ChunkEntry
from baseten.bdn.volumes._models import VolumeEntry
from baseten.bdn.volumes._ref import VolumeRef
from baseten.bdn.volumes._version import Version

# Holes are not stored; they read as zeros, served from this buffer a run at a time.
_ZEROS = bytes(1 << 20)


class VolumeFileReader(io.BufferedIOBase, abc.ABC):
    """Reads one file of a volume version front to back.

    Returned by :meth:`VolumeClient.open`; not constructed directly. Every
    chunk is verified against its recorded digest and length before any of its
    bytes are returned, so a corrupt chunk raises from the ``read`` that would
    first have returned them, and the stream closes itself.

    ``read``, ``read1``, ``readinto``, ``readline``, ``peek``, and iteration
    work; the stream is not seekable. It is not safe to share between threads.
    Closing it never closes the :class:`VolumeClient`.
    """

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        # Before Python 3.12 the io base classes skip abc's instantiation check.
        if cls.__abstractmethods__:
            missing = ", ".join(sorted(cls.__abstractmethods__))
            raise TypeError(
                f"Can't instantiate abstract class {cls.__name__} without {missing}"
            )
        return super().__new__(cls)

    @property
    @abc.abstractmethod
    def version_ref(self) -> VolumeRef:
        """The volume pinned to the version being read."""

    @property
    @abc.abstractmethod
    def entry(self) -> VolumeEntry:
        """The file being read; its ``path`` is where any symlinks on the ref led."""


class _StreamingReader(VolumeFileReader):
    """Fetches chunks ahead of the reader on the client's pool, or inline without one.

    Beyond the chunk being read, at most ``max_ahead`` chunks are in flight or
    fetched ahead, and they are also bounded by ``max_bytes_in_flight``,
    charged twice per chunk for its stored and decoded copies; a chunk larger
    than that is fetched alone. Closing cancels fetches that have not started
    and lets running ones finish in the background.
    """

    def __init__(
        self,
        version: Version,
        entry: VolumeEntry,
        chunks: list[ChunkEntry],
        *,
        executor: ThreadPoolExecutor | None,
        max_ahead: int,
        max_bytes_in_flight: int,
    ) -> None:
        super().__init__()
        self._version_ref = version.ref
        self._entry = entry
        self._version = version
        self._unrequested = deque(chunks)
        self._requested: deque[tuple[ChunkEntry, Future[bytes]]] = deque()
        self._requested_bytes = 0
        self._executor = executor
        self._max_ahead = max_ahead
        self._max_bytes_in_flight = max_bytes_in_flight
        self._current = memoryview(b"")
        self._position = 0
        self._produced = 0
        """Offset in the file just past the last byte made current."""
        self._request_ahead()

    @property
    def version_ref(self) -> VolumeRef:
        return self._version_ref

    @property
    def entry(self) -> VolumeEntry:
        return self._entry

    def readable(self) -> bool:
        self._check_open()
        return True

    def tell(self) -> int:
        self._check_open()
        return self._position

    def read(self, size: int | None = -1) -> bytes:
        self._check_open()
        wanted = self._remaining() if size is None or size < 0 else size
        out = bytearray()
        while len(out) < wanted and (self._current or self._next_chunk()):
            taken = self._current[: wanted - len(out)]
            out += taken
            self._current = self._current[len(taken) :]
        self._position += len(out)
        return bytes(out)

    def read1(self, size: int = -1) -> bytes:
        """At most ``size`` bytes, fetching no more than the next chunk."""
        self._check_open()
        if not self._current:
            self._next_chunk()
        taken = self._current if size < 0 else self._current[:size]
        self._current = self._current[len(taken) :]
        self._position += len(taken)
        return bytes(taken)

    def peek(self, size: int = 0) -> bytes:
        """Buffered bytes without consuming them; lets ``readline`` avoid reading byte by byte."""
        self._check_open()
        if not self._current:
            self._next_chunk()
        # Capped, since readline peeks once per line and a whole chunk per line is quadratic.
        return bytes(self._current[: max(size, io.DEFAULT_BUFFER_SIZE)])

    def close(self) -> None:
        if not self.closed:
            for _, future in self._requested:
                future.cancel()
            self._requested.clear()
            self._unrequested.clear()
            self._current = memoryview(b"")
        super().close()

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on a closed volume file")

    def _remaining(self) -> int:
        return (self._entry.size or 0) - self._position

    def _request_ahead(self) -> None:
        if self._executor is None:
            return
        while self._unrequested:
            charge = 2 * self._unrequested[0].length
            if self._requested and (
                len(self._requested) >= self._max_ahead
                or self._requested_bytes + charge > self._max_bytes_in_flight
            ):
                return
            chunk = self._unrequested.popleft()
            self._requested.append(
                (chunk, self._executor.submit(self._version.read_chunk, chunk))
            )
            self._requested_bytes += charge

    def _next_chunk(self) -> bool:
        """Make the next run of a hole or verified chunk current; ``False`` at the end of the file."""
        upcoming = (
            self._requested[0][0]
            if self._requested
            else self._unrequested[0]
            if self._unrequested
            else None
        )
        hole_end = upcoming.offset if upcoming else self._entry.size or 0
        if self._produced < hole_end:
            run = min(hole_end - self._produced, len(_ZEROS))
            self._current = memoryview(_ZEROS)[:run]
            self._produced += run
            return True
        if upcoming is None:
            return False
        try:
            if self._requested:
                chunk, future = self._requested.popleft()
                self._requested_bytes -= 2 * chunk.length
                data = future.result()
            else:
                chunk = self._unrequested.popleft()
                data = self._version.read_chunk(chunk)
        except BaseException:
            self.close()
            raise
        self._request_ahead()
        self._current = memoryview(data)
        self._produced = chunk.offset + chunk.length
        return True
