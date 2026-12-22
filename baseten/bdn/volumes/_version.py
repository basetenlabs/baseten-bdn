"""One resolved volume version and the verified object reads a file's bytes take."""

from __future__ import annotations

from dataclasses import dataclass

from baseten.bdn.volumes import _manifest, _s3
from baseten.bdn.volumes._cannery import relative_key
from baseten.bdn.volumes._errors import VolumeIntegrityError, VolumeProtocolError
from baseten.bdn.volumes._manifest import (
    ChunkEntry,
    ChunkFileEntry,
    ChunkmapFileEntry,
    FileEntry,
    Manifest,
)
from baseten.bdn.volumes._ref import VolumeRef


@dataclass(frozen=True)
class Version:
    """One resolved version: its pin, where its objects live, and its manifest."""

    ref: VolumeRef
    """The volume pinned to this version, with no path."""

    org_id: str
    store: _s3.ObjectStore
    manifest: Manifest

    def key(self, relative_key: str) -> str:
        return object_key(self.org_id, self.ref.namespace, relative_key)

    def chunks(self, entry: FileEntry) -> list[ChunkEntry]:
        """A file's chunks in offset order, reading and verifying its chunkmap if it has one."""
        if isinstance(entry, ChunkFileEntry):
            # An empty file's chunk is the empty digest; nothing to fetch.
            return [entry.chunk] if entry.chunk.length else []
        if entry.is_binary:
            return self._read_binary_chain(entry)
        data = self._get_chunkmap_object(
            entry.target.relative_key, entry.digest, binary=False
        )
        return list(_manifest.parse_chunkmap(data, entry.size, sparse=entry.sparse))

    def read_chunk(self, chunk: ChunkEntry) -> bytes:
        """One chunk's decoded bytes, verified against its recorded digest and length.

        The stored body and the decoded bytes coexist until this returns, so
        callers bounding memory charge twice the chunk's length.
        """
        body, content_type = self.store.get(self.key(chunk.target.relative_key))
        data = _s3.decode_object(
            body, content_type, expected_kind="chunk", expected_digest=chunk.digest
        )
        if len(data) != chunk.length:
            raise VolumeIntegrityError(
                f"chunk {chunk.digest} is {len(data)} bytes, the record says {chunk.length}"
            )
        return data

    def _get_chunkmap_object(
        self, relative_key: str, digest: str, *, binary: bool
    ) -> bytes:
        """GET a chunkmap object; the writer may store one under a chunk Content-Type.

        The format is the file record's (``binary``); its bytes must agree, which
        parsing enforces (a ``CMAP`` magic or JSONL lines).
        """
        body, content_type = self.store.get(self.key(relative_key))
        as_chunk = _s3.content_kind(content_type) == "chunk"
        return _s3.decode_object(
            body,
            content_type,
            expected_kind="chunk" if as_chunk else "chunkmap",
            expected_digest=digest,
            versions=("v2",) if binary and not as_chunk else ("v1",),
        )

    def _read_binary_chain(self, entry: ChunkmapFileEntry) -> list[ChunkEntry]:
        """Follow a binary chunkmap's ``next`` links, head first, one GET per segment."""
        assert entry.content_size is not None
        segments: list[_manifest.BinarySegment] = []
        seen: set[str] = set()
        digest: str | None = entry.digest
        key = entry.target.relative_key
        while digest is not None:
            if digest in seen:
                raise VolumeProtocolError(f"chunkmap chain cycles back to {digest}")
            if len(segments) >= _manifest.MAX_CHUNKMAP_SEGMENTS:
                raise VolumeProtocolError(
                    f"chunkmap chain has more than {_manifest.MAX_CHUNKMAP_SEGMENTS} segments"
                )
            seen.add(digest)
            data = self._get_chunkmap_object(key, digest, binary=True)
            if not segments and len(data) != entry.head_size:
                raise VolumeProtocolError(
                    f"head chunkmap segment is {len(data)} bytes, "
                    f"the file record says {entry.head_size}"
                )
            segment = _manifest.parse_binary_segment(data)
            segments.append(segment)
            digest = segment.next_digest
            if digest is not None:
                key = relative_key(digest)
        return list(
            _manifest.join_binary_chain(
                segments, entry.content_size, sparse=entry.sparse
            )
        )


def object_key(org_id: str, namespace: str, relative_key: str) -> str:
    return f"bdn/{org_id}/{namespace}/{relative_key}"
