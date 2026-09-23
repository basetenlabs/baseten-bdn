"""Manifest and chunkmap records, the containment gate, and entry selection.

A manifest is JSONL: one minified record per line, discriminated on ``_type``
and, for files, ``_kind``. It is flat; every entry carries its full path and
records may arrive in any order. A large file's record points at a chunkmap:
a JSONL object (manifest schema v1) or a chain of binary ``CMAP`` segments
(manifest schema v2).
"""

from __future__ import annotations

import datetime as dt
import posixpath
import re
import struct
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from baseten.bdn.volumes._cannery import DIGEST_PATTERN, ObjectTarget, relative_key
from baseten.bdn.volumes._errors import (
    VolumePathError,
    VolumeProtocolError,
    VolumeUnsupportedError,
)
from baseten.bdn.volumes._models import (
    VolumeEntry,
    VolumeEntryKind,
)

MAX_SYMLINK_HOPS = 40
# RFC 3339 with up to nanosecond precision, as the manifest records it.
_RFC3339 = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})$"
)


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)


MANIFEST_SCHEMAS = ("v1", "v2")


MAX_MANIFEST_SHARDS = 64


class ManifestHeader(_Record):
    type: Literal["manifest_header"] = Field(alias="_type")
    entry_count: int = Field(ge=0)
    manifest_schema: str
    total_size: int = Field(ge=0)
    kind: Literal["head", "shard"] | None = Field(default=None, alias="_kind")
    """``head`` or ``shard`` for a sharded manifest; absent for a single document."""
    shards: int | None = Field(default=None, ge=1, le=MAX_MANIFEST_SHARDS)
    """Head only: how many ``manifest_shard`` records follow."""


class ManifestShardRef(_Record):
    """A head document's pointer to one shard, in canonical path order."""

    type: Literal["manifest_shard"] = Field(alias="_type")
    digest: str = Field(pattern=DIGEST_PATTERN)
    entry_count: int = Field(ge=1)
    first_path: str
    total_size: int = Field(ge=0)


class Provenance(_Record):
    type: Literal["provenance", "prefix_provenance", "path_provenance"] = Field(
        alias="_type"
    )


class ChunkEntry(_Record):
    digest: str = Field(pattern=DIGEST_PATTERN)
    length: int = Field(ge=0)
    offset: int = Field(ge=0)
    target: ObjectTarget


class _PathEntry(_Record):
    path: str
    mode: str = Field(pattern=r"^[0-7]{3,7}$")
    mtime: str | None = None

    @model_validator(mode="after")
    def _mtime_parses(self) -> _PathEntry:
        if self.mtime is not None and not _RFC3339.fullmatch(self.mtime):
            raise ValueError(f"mtime {self.mtime!r} is not an RFC 3339 timestamp")
        return self

    @property
    def mode_bits(self) -> int:
        return int(self.mode, 8)

    @property
    def clean_path(self) -> str:
        # Pre-rule manifests carry a leading slash; every join strips it.
        return self.path.lstrip("/")

    @property
    def mtime_ns(self) -> int | None:
        """Recorded modification time as nanoseconds since the epoch."""
        if self.mtime is None:
            return None
        match = _RFC3339.fullmatch(self.mtime)
        assert match is not None, "validated on construction"
        base, fraction, zone = match.groups()
        seconds = dt.datetime.fromisoformat(base + ("+00:00" if zone == "Z" else zone))
        return int(seconds.timestamp()) * 1_000_000_000 + int(
            (fraction or "").ljust(9, "0")
        )

    @property
    def mtime_datetime(self) -> dt.datetime | None:
        ns = self.mtime_ns
        if ns is None:
            return None
        # Integer arithmetic: a float of nanoseconds since the epoch rounds the microseconds.
        seconds, remainder = divmod(ns, 1_000_000_000)
        return dt.datetime.fromtimestamp(seconds, tz=dt.UTC) + dt.timedelta(
            microseconds=remainder // 1000
        )


class DirectoryEntry(_PathEntry):
    type: Literal["directory"] = Field(alias="_type")


class SymlinkEntry(_PathEntry):
    type: Literal["symlink"] = Field(alias="_type")
    target: str


class ChunkFileEntry(_PathEntry):
    """A file stored as one chunk; an empty file has a zero-length chunk."""

    type: Literal["file"] = Field(alias="_type")
    kind: Literal["chunk"] = Field(alias="_kind")
    chunk: ChunkEntry
    link_group: int | None = None

    @model_validator(mode="after")
    def _chunk_starts_at_zero(self) -> ChunkFileEntry:
        if self.chunk.offset != 0:
            raise ValueError(
                f"single-chunk file {self.path!r} has chunk offset {self.chunk.offset}"
            )
        return self

    @property
    def size(self) -> int:
        return self.chunk.length


class ChunkmapFileEntry(_PathEntry):
    """A file whose chunks are listed in a separate chunkmap object."""

    type: Literal["file"] = Field(alias="_type")
    kind: Literal["chunkmap"] = Field(alias="_kind")
    digest: str = Field(pattern=DIGEST_PATTERN)
    recorded_size: int = Field(alias="size", ge=0)
    """The JSON ``size``: the file's length, or for a binary chunkmap the head
    segment's byte size. Read ``size`` and ``head_size`` instead."""
    target: ObjectTarget
    link_group: int | None = None
    content_size: int | None = Field(default=None, ge=0)
    """Set exactly when ``digest`` names a binary chunkmap (schema v2): the file's length."""
    sparse: bool = False
    """The chunkmap may carry hole entries, which read as zeros."""

    @property
    def is_binary(self) -> bool:
        return self.content_size is not None

    @property
    def size(self) -> int:
        """The file's length, whichever chunkmap format names its chunks."""
        if self.content_size is None:
            return self.recorded_size
        return self.content_size

    @property
    def head_size(self) -> int | None:
        """Byte size of the head segment of a binary chunkmap; None for a JSONL one."""
        return None if self.content_size is None else self.recorded_size


class SlabmapFileEntry(_PathEntry):
    """Recognized so the manifest parses; rejected because nothing reads slabmaps yet."""

    type: Literal["file"] = Field(alias="_type")
    kind: Literal["slabmap"] = Field(alias="_kind")


FileEntry = ChunkFileEntry | ChunkmapFileEntry
PathEntry = DirectoryEntry | SymlinkEntry | ChunkFileEntry | ChunkmapFileEntry
_ManifestRecord = Annotated[
    ManifestHeader
    | ManifestShardRef
    | Provenance
    | DirectoryEntry
    | SymlinkEntry
    | Annotated[
        ChunkFileEntry | ChunkmapFileEntry | SlabmapFileEntry,
        Field(discriminator="kind"),
    ],
    Field(discriminator="type"),
]
_MANIFEST_RECORD = TypeAdapter(_ManifestRecord)


class ChunkmapHeader(_Record):
    type: Literal["chunkmap_header"] = Field(alias="_type")
    chunk_count: int = Field(ge=0)
    file_size: int = Field(ge=0)


class ChunkmapChunk(ChunkEntry):
    type: Literal["chunk"] = Field(alias="_type")
    hole: Literal[False] = False


class ChunkmapHole(_Record):
    """``length`` bytes of zeros at ``offset``, backed by no object."""

    type: Literal["chunk"] = Field(alias="_type")
    hole: Literal[True]
    length: int = Field(gt=0)
    offset: int = Field(ge=0)


def _chunkmap_tag(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    if value.get("_type") == "chunkmap_header":
        return "header"
    return "hole" if value.get("hole") is True else "chunk"


_ChunkmapRecord = Annotated[
    Annotated[ChunkmapHeader, Tag("header")]
    | Annotated[ChunkmapChunk, Tag("chunk")]
    | Annotated[ChunkmapHole, Tag("hole")],
    Discriminator(_chunkmap_tag),
]
_CHUNKMAP_RECORD = TypeAdapter(_ChunkmapRecord)


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    header: ManifestHeader
    entries: tuple[PathEntry, ...]

    def public_entries(self, paths: Iterable[str] | None = None) -> list[VolumeEntry]:
        """Entries as callers see them, slash-prefixed and in path order, optionally only ``paths``."""
        wanted = None if paths is None else set(paths)
        selected = [e for e in self.entries if wanted is None or e.clean_path in wanted]
        selected.sort(key=lambda entry: entry.clean_path.split("/"))
        return [public_entry(entry) for entry in selected]

    def files(self) -> list[FileEntry]:
        return [
            e
            for e in self.entries
            if isinstance(e, (ChunkFileEntry, ChunkmapFileEntry))
        ]


def public_entry(entry: PathEntry) -> VolumeEntry:
    if isinstance(entry, DirectoryEntry):
        kind, size, target = VolumeEntryKind.DIRECTORY, None, None
    elif isinstance(entry, SymlinkEntry):
        kind, size, target = VolumeEntryKind.SYMLINK, None, entry.target
    else:
        kind, size, target = VolumeEntryKind.FILE, entry.size, None
    return VolumeEntry(
        path="/" + entry.clean_path,
        kind=kind,
        size=size,
        mode=entry.mode_bits,
        mtime=entry.mtime_datetime,
        link_target=target,
    )


def _lines(body: bytes, what: str) -> list[bytes]:
    lines = [line for line in body.split(b"\n") if line]
    if not lines:
        raise VolumeProtocolError(f"{what} is empty")
    return lines


class ManifestDocument(BaseModel):
    """One parsed manifest object: a whole manifest, a sharded head, or one shard."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    header: ManifestHeader
    shards: tuple[ManifestShardRef, ...]
    entries: tuple[PathEntry, ...]


def parse_manifest_document(body: bytes) -> ManifestDocument:
    header: ManifestHeader | None = None
    shards: list[ManifestShardRef] = []
    entries: list[PathEntry] = []
    for number, line in enumerate(_lines(body, "manifest"), start=1):
        try:
            record = _MANIFEST_RECORD.validate_json(line)
        except ValidationError as error:
            raise VolumeProtocolError(
                f"manifest line {number} is off contract: {error}"
            ) from error
        if isinstance(record, ManifestHeader):
            if header is not None:
                raise VolumeProtocolError("manifest carries two headers")
            header = record
        elif isinstance(record, ManifestShardRef):
            shards.append(record)
        elif isinstance(record, Provenance):
            continue
        elif isinstance(record, SlabmapFileEntry):
            raise VolumeUnsupportedError(
                f"slabmap files are not supported yet: {record.path!r}"
            )
        else:
            entries.append(record)
    if header is None:
        raise VolumeProtocolError("manifest has no manifest_header record")
    if header.manifest_schema not in MANIFEST_SCHEMAS:
        raise VolumeUnsupportedError(
            f"manifest schema {header.manifest_schema!r} is newer than this SDK reads; upgrade"
        )
    return ManifestDocument(header=header, shards=tuple(shards), entries=tuple(entries))


def parse_manifest(body: bytes) -> Manifest:
    """A manifest that is one document; a sharded head or a bare shard is refused."""
    document = parse_manifest_document(body)
    if document.header.kind is not None or document.shards:
        raise VolumeProtocolError(
            f"manifest is a sharded {document.header.kind or 'document'}, not a whole manifest"
        )
    return Manifest(header=document.header, entries=document.entries)


def _canonical_key(path: str) -> tuple[bytes, ...]:
    """Canonical path order: byte order per component, so ``/`` sorts before any byte."""
    return tuple(part.encode() for part in path.lstrip("/").split("/"))


def check_manifest_head(head: ManifestDocument) -> tuple[ManifestShardRef, ...]:
    """Validate a sharded head against its own header and return its shard list."""
    header = head.header
    if header.kind != "head" or header.shards is None:
        raise VolumeProtocolError("manifest head header is not marked head with shards")
    if head.entries:
        raise VolumeProtocolError("manifest head carries entries")
    refs = head.shards
    if len(refs) != header.shards:
        raise VolumeProtocolError(
            f"manifest head counts {header.shards} shards, lists {len(refs)}"
        )
    if len({ref.digest for ref in refs}) != len(refs):
        raise VolumeProtocolError("manifest head lists a shard digest twice")
    if sum(ref.entry_count for ref in refs) != header.entry_count:
        raise VolumeProtocolError("manifest shard entry counts do not sum to the head")
    if sum(ref.total_size for ref in refs) != header.total_size:
        raise VolumeProtocolError("manifest shard sizes do not sum to the head")
    keys = [_canonical_key(ref.first_path) for ref in refs]
    if any(a >= b for a, b in pairwise(keys)):
        raise VolumeProtocolError("manifest shards are not in strict path order")
    return refs


def join_manifest_shards(
    head: ManifestDocument, shards: Sequence[tuple[ManifestShardRef, ManifestDocument]]
) -> Manifest:
    """Check each fetched shard against the head's record of it and join them in order."""
    entries: list[PathEntry] = []
    for ref, shard in shards:
        header = shard.header
        if header.kind != "shard" or header.shards is not None or shard.shards:
            raise VolumeProtocolError(
                f"manifest shard {ref.digest} is not a plain shard document"
            )
        if header.manifest_schema != head.header.manifest_schema:
            raise VolumeProtocolError(
                f"manifest shard {ref.digest} schema differs from the head"
            )
        if not shard.entries or len(shard.entries) != header.entry_count:
            raise VolumeProtocolError(
                f"manifest shard {ref.digest} has {len(shard.entries)} entries, "
                f"header counts {header.entry_count}"
            )
        if (header.entry_count, header.total_size) != (ref.entry_count, ref.total_size):
            raise VolumeProtocolError(
                f"manifest shard {ref.digest} disagrees with the head's record of it"
            )
        if shard.entries[0].path != ref.first_path:
            raise VolumeProtocolError(
                f"manifest shard {ref.digest} starts at {shard.entries[0].path!r}, "
                f"the head says {ref.first_path!r}"
            )
        entries.extend(shard.entries)
    keys = [_canonical_key(entry.path) for entry in entries]
    if any(a >= b for a, b in pairwise(keys)):
        raise VolumeProtocolError("manifest shard entries are not in strict path order")
    header = ManifestHeader(
        type="manifest_header",
        entry_count=head.header.entry_count,
        manifest_schema=head.header.manifest_schema,
        total_size=head.header.total_size,
    )
    return Manifest(header=header, entries=tuple(entries))


def parse_chunkmap(
    body: bytes, expected_size: int, *, sparse: bool = False
) -> list[ChunkmapChunk]:
    """Data chunks of a JSONL chunkmap, in file order; holes read as zeros."""
    header: ChunkmapHeader | None = None
    entries: list[ChunkmapChunk | ChunkmapHole] = []
    for number, line in enumerate(_lines(body, "chunkmap"), start=1):
        try:
            record = _CHUNKMAP_RECORD.validate_json(line)
        except ValidationError as error:
            raise VolumeProtocolError(
                f"chunkmap line {number} is off contract: {error}"
            ) from error
        if isinstance(record, ChunkmapHeader):
            if header is not None:
                raise VolumeProtocolError("chunkmap carries two headers")
            header = record
        else:
            entries.append(record)
    if header is None:
        raise VolumeProtocolError("chunkmap has no chunkmap_header record")
    if header.chunk_count != len(entries):
        raise VolumeProtocolError(
            f"chunkmap header counts {header.chunk_count} chunks, found {len(entries)}"
        )
    if header.file_size != expected_size:
        raise VolumeProtocolError(
            f"chunkmap file_size {header.file_size} does not match the file record's {expected_size}"
        )
    # Contiguous from zero: a gap or overlap would leave the preallocated
    # file with zeros or torn bytes that no digest check would catch.
    expected_offset = 0
    for entry in entries:
        if entry.offset != expected_offset:
            raise VolumeProtocolError(
                f"chunkmap chunk at offset {entry.offset} is not contiguous (expected {expected_offset})"
            )
        expected_offset += entry.length
    if expected_offset != expected_size:
        raise VolumeProtocolError(
            f"chunkmap chunks sum to {expected_offset} bytes, file is {expected_size}"
        )
    has_holes = any(isinstance(entry, ChunkmapHole) for entry in entries)
    if has_holes and not sparse:
        raise VolumeProtocolError("chunkmap has holes under a file not marked sparse")
    if sparse and not has_holes:
        raise VolumeProtocolError("file is marked sparse but its chunkmap has no holes")
    return [entry for entry in entries if isinstance(entry, ChunkmapChunk)]


# Each constant is fixed by the schema v2 chunkmap format.
CHUNKMAP_MAGIC = b"CMAP"  # segment magic
MAX_CHUNKMAP_SEGMENTS = 64  # most segments in one chain
MAX_OBJECT_SIZE = 8 * 1024 * 1024  # largest object, equal to the chunk size
_LINE = 64  # header and entry size in bytes
# Little-endian, no padding: magic, version, flags, reserved, entry count,
# chunk size, total content size, next digest, reserved.
_SEGMENT_HEADER = struct.Struct("<4sHBBIIQ33s7s")
# offset, length, reserved, digest (all zero for a hole).
_SEGMENT_ENTRY = struct.Struct("<QI19s33s")
_FLAG_HAS_NEXT = 1
_FLAG_IS_CONTINUATION = 2
_FLAG_HAS_HOLES = 4
_FLAGS_DEFINED = _FLAG_HAS_NEXT | _FLAG_IS_CONTINUATION | _FLAG_HAS_HOLES
# A digest is one prefix byte (object kind << 3 | hash algorithm) and 32 hash
# bytes. Blake3 is algorithm 1; chunks are kind 0 and chunkmaps kind 1.
_CHUNK_BLAKE3_PREFIX = 0x01
_CHUNKMAP_BLAKE3_PREFIX = 0x09


class BinarySegment(BaseModel):
    """One decoded ``CMAP`` segment: its entries and the digest of the next segment.

    Three version numbers are in play: the manifest ``manifest_schema`` ``v2``,
    the object Content-Type ``chunkmap.v2``, and the segment's own format
    version, which is 1.
    """

    model_config = ConfigDict(frozen=True)

    chunk_size: int
    total_content_size: int
    is_continuation: bool
    next_digest: str | None
    chunks: tuple[ChunkmapChunk, ...]
    """Data chunks only, in file order; holes are accounted for in ``covered``."""
    covered: tuple[tuple[int, int], ...]
    """Every entry's (offset, length), holes included."""
    has_holes: bool


def parse_binary_segment(data: bytes) -> BinarySegment:
    """Decode one binary chunkmap segment, refusing any non-canonical byte."""
    if len(data) < _LINE:
        raise VolumeProtocolError(
            f"chunkmap segment is {len(data)} bytes, under its header"
        )
    if len(data) > MAX_OBJECT_SIZE:
        raise VolumeProtocolError(
            f"chunkmap segment is {len(data)} bytes, over the {MAX_OBJECT_SIZE} object limit"
        )
    (
        magic,
        version,
        flags,
        reserved,
        chunk_count,
        chunk_size,
        total,
        next_raw,
        tail,
    ) = _SEGMENT_HEADER.unpack_from(data)
    if magic != CHUNKMAP_MAGIC:
        raise VolumeProtocolError("chunkmap segment has the wrong magic")
    if version != 1:
        raise VolumeProtocolError(f"unsupported chunkmap segment version {version}")
    if flags & ~_FLAGS_DEFINED:
        raise VolumeProtocolError("chunkmap segment sets an undefined flag")
    if reserved != 0 or any(tail):
        raise VolumeProtocolError("chunkmap segment has a non-zero reserved byte")
    if not 0 < chunk_size <= MAX_OBJECT_SIZE:
        raise VolumeProtocolError(f"chunkmap chunk_size {chunk_size} is out of range")
    if len(data) != _LINE + chunk_count * _LINE:
        raise VolumeProtocolError(
            f"chunkmap segment is {len(data)} bytes, header counts {chunk_count} entries"
        )
    has_next = bool(flags & _FLAG_HAS_NEXT)
    if has_next == (not any(next_raw)):
        raise VolumeProtocolError("chunkmap HAS_NEXT disagrees with its next digest")
    next_digest: str | None = None
    if has_next:
        if next_raw[0] != _CHUNKMAP_BLAKE3_PREFIX:
            raise VolumeProtocolError("chunkmap next is not a blake3 chunkmap digest")
        next_digest = "b3:" + next_raw[1:].hex()
    chunks: list[ChunkmapChunk] = []
    covered: list[tuple[int, int]] = []
    hole_seen = False
    for index in range(chunk_count):
        offset, length, entry_reserved, raw = _SEGMENT_ENTRY.unpack_from(
            data, _LINE * (index + 1)
        )
        if any(entry_reserved):
            raise VolumeProtocolError("chunkmap entry has a non-zero reserved byte")
        covered.append((offset, length))
        if not any(raw):
            hole_seen = True
            continue
        if raw[0] != _CHUNK_BLAKE3_PREFIX:
            raise VolumeProtocolError("chunkmap entry is not a blake3 chunk digest")
        digest = "b3:" + raw[1:].hex()
        chunks.append(
            ChunkmapChunk(
                type="chunk",
                digest=digest,
                length=length,
                offset=offset,
                target=ObjectTarget(relative_key=relative_key(digest)),
            )
        )
    if hole_seen != bool(flags & _FLAG_HAS_HOLES):
        raise VolumeProtocolError("chunkmap HAS_HOLES disagrees with its entries")
    return BinarySegment(
        chunk_size=chunk_size,
        total_content_size=total,
        is_continuation=bool(flags & _FLAG_IS_CONTINUATION),
        next_digest=next_digest,
        chunks=tuple(chunks),
        covered=tuple(covered),
        has_holes=hole_seen,
    )


def join_binary_chain(
    segments: Sequence[BinarySegment], expected_size: int, *, sparse: bool
) -> list[ChunkmapChunk]:
    """Check a head-first chain against the file record and return its data chunks."""
    if not segments or segments[0].is_continuation:
        raise VolumeProtocolError("chunkmap chain does not start at a head segment")
    chunk_size = segments[0].chunk_size
    chunks: list[ChunkmapChunk] = []
    expected_offset = 0
    for position, segment in enumerate(segments):
        if position > 0 and not segment.is_continuation:
            raise VolumeProtocolError(
                "chunkmap continuation segment is flagged as a head"
            )
        if position > 0 and not segment.covered:
            raise VolumeProtocolError("chunkmap continuation segment has no entries")
        if segment.chunk_size != chunk_size:
            raise VolumeProtocolError("chunkmap segments disagree on chunk_size")
        if segment.total_content_size != expected_size:
            raise VolumeProtocolError(
                f"chunkmap segment covers {segment.total_content_size} bytes, "
                f"the file record says {expected_size}"
            )
        for offset, length in segment.covered:
            if offset != expected_offset:
                raise VolumeProtocolError(
                    f"chunkmap entry at offset {offset} is not contiguous (expected {expected_offset})"
                )
            if length == 0 or length > chunk_size:
                raise VolumeProtocolError(
                    f"chunkmap entry of {length} bytes breaks chunk_size"
                )
            expected_offset += length
            if expected_offset < expected_size and length != chunk_size:
                raise VolumeProtocolError("chunkmap has a short chunk before the last")
        chunks.extend(segment.chunks)
    has_holes = any(segment.has_holes for segment in segments)
    if has_holes and not sparse:
        raise VolumeProtocolError("chunkmap has holes under a file not marked sparse")
    if sparse and not has_holes:
        raise VolumeProtocolError("file is marked sparse but its chunkmap has no holes")
    if expected_offset != expected_size:
        raise VolumeProtocolError(
            f"chunkmap entries sum to {expected_offset} bytes, file is {expected_size}"
        )
    return chunks


def _normalize(path: str) -> str:
    """Collapse ``.`` and ``//`` without following ``..`` above the root."""
    parts: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise VolumePathError(f"path escapes the volume root: {path!r}")
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts)


class ContainedPaths:
    """Every entry path and symlink target, checked to stay inside the tree.

    Runs before anything is written, so a hostile or corrupt manifest cannot
    place a single byte outside ``dest_dir``. Symlink targets are walked one
    component at a time with symlinks followed at every component, so a
    ``..`` after a link that itself points upward is counted against the real
    location, not the spelled one. Also renders each symlink's target
    relative to the link, the only encoding that survives relocating the tree.
    """

    def __init__(self, entries: tuple[PathEntry, ...]) -> None:
        self.by_path: dict[str, PathEntry] = {}
        for entry in entries:
            path = entry.clean_path
            if not path or "\x00" in path:
                raise VolumePathError(
                    f"entry has an empty path or a NUL byte: {entry.path!r}"
                )
            if _normalize(path) != path:
                raise VolumePathError(f"entry path is not normalized: {entry.path!r}")
            if path in self.by_path:
                raise VolumePathError(f"entry path appears twice: {path!r}")
            self.by_path[path] = entry
        self._rendered: dict[str, str] = {}
        for path, entry in self.by_path.items():
            self._check_ancestors(path)
            if isinstance(entry, SymlinkEntry):
                self._real_target(path, entry.target, hops=0)
                self._rendered[path] = self._render(path, entry.target)

    def file_at(self, path: str) -> FileEntry:
        """The regular file at ``path``, following symlinks at every component.

        Symlinks are followed by the same walk the containment gate uses, so
        a path resolves exactly where a pulled tree's link would lead.
        """
        spelled = path.strip("/")
        real: list[str] = []
        for part in spelled.split("/"):
            real.append(part)
            here = "/".join(real)
            entry = self.by_path.get(here)
            if isinstance(entry, SymlinkEntry):
                real = self._real_target(here, entry.target, hops=0)
        resolved = "/".join(real)
        named = f"/{spelled}" + (
            f" (resolved to /{resolved})" if resolved != spelled else ""
        )
        entry = self.by_path.get(resolved)
        if isinstance(entry, (ChunkFileEntry, ChunkmapFileEntry)):
            return entry
        if (
            isinstance(entry, DirectoryEntry)
            or not resolved
            or any(other.startswith(resolved + "/") for other in self.by_path)
        ):
            raise VolumePathError(
                f"{named} is a directory; only a file has bytes to read"
            )
        raise VolumePathError(f"the version has no file at {named}")

    def rendered_symlink_target(self, entry: SymlinkEntry) -> str:
        """The target relative to the link's directory."""
        return self._rendered[entry.clean_path]

    def _check_ancestors(self, path: str) -> None:
        parent = posixpath.dirname(path)
        while parent:
            ancestor = self.by_path.get(parent)
            if ancestor is not None and not isinstance(ancestor, DirectoryEntry):
                raise VolumePathError(
                    f"{path!r} is nested beneath the non-directory {parent!r}"
                )
            parent = posixpath.dirname(parent)

    def _real_target(self, link_path: str, target: str, *, hops: int) -> list[str]:
        """Resolve ``target`` from ``link_path`` to real components inside the tree."""
        if not target or "\x00" in target:
            raise VolumePathError(
                f"symlink {link_path!r} has an empty target or a NUL byte"
            )
        if hops > MAX_SYMLINK_HOPS:
            raise VolumePathError(
                f"symlink {link_path!r} forms a chain longer than {MAX_SYMLINK_HOPS} hops"
            )
        real = (
            []
            if target.startswith("/")
            else [p for p in posixpath.dirname(link_path).split("/") if p]
        )
        for part in target.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if not real:
                    raise VolumePathError(
                        f"symlink {link_path!r} -> {target!r} escapes the volume root"
                    )
                real.pop()
                continue
            real.append(part)
            here = "/".join(real)
            entry = self.by_path.get(here)
            # A symlink at any component redirects the rest of the walk, so
            # the depth that later `..` components pop from is the real one.
            if isinstance(entry, SymlinkEntry):
                real = self._real_target(here, entry.target, hops=hops + 1)
        return real

    def _render(self, link_path: str, target: str) -> str:
        if not target.startswith("/"):
            return target
        resolved = _normalize(target)
        link_dir = posixpath.dirname(link_path)
        return posixpath.relpath(resolved or ".", start=link_dir or ".")


class Layout:
    """Where each entry lands below the destination: at its own path, or below a stripped root.

    ``root`` is the volume directory the destination stands for; ``""`` is
    the volume root, which relocates nothing. An entry outside ``root``,
    which is only ever ``root`` itself or a directory above it, has no place
    and is not written.
    """

    def __init__(self, contained: ContainedPaths, root: str = "") -> None:
        self.root = root
        self._contained = contained

    @classmethod
    def stripped(
        cls, contained: ContainedPaths, ref_path: str, selected: set[str]
    ) -> Layout:
        """The layout that drops ``ref_path``, checked against ``selected`` before anything is written.

        A directory's contents land directly below the destination and a
        file lands by its basename. Every selected entry must be at or under
        ``ref_path`` or be one of its ancestors, and every selected symlink
        must resolve inside the relocated tree.
        """
        at = contained.by_path.get(ref_path)
        if isinstance(at, SymlinkEntry):
            raise VolumePathError(
                f"strip_prefix needs a directory or a file, and /{ref_path} is a symlink"
            )
        root = (
            posixpath.dirname(ref_path)
            if at is not None and not isinstance(at, DirectoryEntry)
            else ref_path
        )
        layout = cls(contained, root)
        for path in sorted(selected):
            if not (
                path == ref_path
                or path.startswith(ref_path + "/")
                or ref_path.startswith(path + "/")
            ):
                raise VolumePathError(
                    f"/{path} is outside /{ref_path}, so strip_prefix has no place for it; "
                    "an include must select within the ref's path"
                )
            entry = contained.by_path[path]
            if isinstance(entry, SymlinkEntry) and layout.dest(path) is not None:
                layout._stripped_target(entry)
        return layout

    def dest(self, path: str) -> str | None:
        """``path`` relative to the destination, or ``None`` when it has no place there."""
        if not self.root:
            return path
        if path.startswith(self.root + "/"):
            return path[len(self.root) + 1 :]
        return None

    def symlink_target(self, entry: SymlinkEntry) -> str:
        """The target to create, relative to the link's directory below the destination."""
        if not self.root:
            return self._contained.rendered_symlink_target(entry)
        return self._stripped_target(entry)

    def _stripped_target(self, entry: SymlinkEntry) -> str:
        # Containment was judged against the whole volume; a target that stays
        # inside it can still climb above the root this layout relocates.
        link = entry.clean_path
        resolved = posixpath.normpath(
            posixpath.join(
                posixpath.dirname(link), self._contained.rendered_symlink_target(entry)
            )
        )
        if resolved != self.root and not resolved.startswith(self.root + "/"):
            raise VolumePathError(
                f"symlink /{link} points at /{resolved}, which is outside /{self.root}, "
                "so strip_prefix has no place for it"
            )
        target = resolved[len(self.root) + 1 :] if resolved != self.root else "."
        link_dir = posixpath.dirname(self.dest(link) or "")
        return posixpath.relpath(target, start=link_dir or ".")


def hardlink_groups(entries: Iterable[PathEntry]) -> dict[int, list[str]]:
    """Paths per ``link_group``, in manifest order; the first one is materialized."""
    groups: dict[int, list[str]] = defaultdict(list)
    for entry in entries:
        if (
            isinstance(entry, (ChunkFileEntry, ChunkmapFileEntry))
            and entry.link_group is not None
        ):
            groups[entry.link_group].append(entry.clean_path)
    return {group: paths for group, paths in groups.items() if len(paths) > 1}


def implicit_directories(paths: Iterable[str]) -> list[str]:
    """Every ancestor directory the given entry paths need, shallowest first."""
    seen: set[str] = set()
    for path in paths:
        parent = posixpath.dirname(path)
        while parent and parent not in seen:
            seen.add(parent)
            parent = posixpath.dirname(parent)
    return sorted(seen, key=lambda path: path.count("/"))


def listed_entries(
    entries: tuple[PathEntry, ...], path: str | None, *, recursive: bool
) -> list[VolumeEntry]:
    """The entries beneath ``path``: its immediate children, or every descendant with ``recursive``.

    A child directory no record describes is synthesized from the paths
    beneath it, since a version published before directory records were
    required can describe one only that way. The recursive form synthesizes
    nothing and lists what the version records.
    """
    root = (path or "").strip("/")
    by_path = {entry.clean_path: entry for entry in entries}
    at = by_path.get(root) if root else None
    if at is not None and not isinstance(at, DirectoryEntry):
        kind = public_entry(at).kind
        raise VolumePathError(f"/{root} is a {kind}, which has no entries beneath it")
    prefix = f"{root}/" if root else ""
    beneath = [entry for entry in entries if entry.clean_path.startswith(prefix)]
    if root and at is None and not beneath:
        raise VolumePathError(f"the version has no entry at /{root}")
    if recursive:
        beneath.sort(key=lambda entry: entry.clean_path.split("/"))
        return [public_entry(entry) for entry in beneath]
    children: dict[str, VolumeEntry] = {}
    for entry in beneath:
        name, deeper, _ = entry.clean_path.removeprefix(prefix).partition("/")
        if not deeper:
            # A record for the directory itself replaces a synthesized one.
            children[name] = public_entry(entry)
        elif name not in children:
            children[name] = VolumeEntry(
                path=f"/{prefix}{name}", kind=VolumeEntryKind.DIRECTORY
            )
    return sorted(children.values(), key=lambda entry: entry.path.split("/"))


def select_paths(
    entries: tuple[PathEntry, ...], include: Sequence[str]
) -> set[str] | None:
    """Entry paths named by ``include``, or ``None`` when nothing narrows.

    Each include is an exact path or a directory whose contents are wanted,
    matched on slash boundaries and relative to the volume root. Recorded
    ancestors of a selected entry are selected too, so their modes apply. An
    include that matches nothing is an error rather than a smaller pull.
    """
    prefixes = {item.strip("/") for item in include}
    prefixes.discard("")
    if not prefixes:
        return None
    by_path = {entry.clean_path: entry for entry in entries}
    selected: set[str] = set()
    for prefix in prefixes:
        matched = {
            path for path in by_path if path == prefix or path.startswith(prefix + "/")
        }
        if not matched:
            raise VolumePathError(f"include {prefix!r} matches no entry in the volume")
        selected |= matched
    for path in list(selected):
        parent = posixpath.dirname(path)
        while parent:
            if parent in by_path:
                selected.add(parent)
            parent = posixpath.dirname(parent)
    return selected
