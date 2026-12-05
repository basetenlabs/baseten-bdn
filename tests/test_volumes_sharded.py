"""Sharded manifests, chunkmaps stored under a chunk Content-Type, and real-writer fixtures."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import pytest

from baseten.bdn.volumes import VolumeProtocolError, _manifest
from baseten.bdn.volumes._errors import VolumeUnsupportedError
from tests.volume_fixtures import (
    MANIFEST,
    MANIFEST_V2,
    NAMESPACE,
    PROVENANCE,
    VOLUME,
    Dir,
    FakeServices,
    File,
    Symlink,
    Volume,
    build_volume,
    digest_of,
    jsonl,
    zstd,
)

REF = f"bdn:{NAMESPACE}/{VOLUME}:step-100"
FIXTURES = Path(__file__).parent / "fixtures" / "real_writer"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="pull is POSIX only")


def _canonical(path: str) -> tuple[bytes, ...]:
    return tuple(part.encode() for part in path.lstrip("/").split("/"))


def _tree() -> dict[str, File | Dir | Symlink]:
    return {
        "a.txt": File(b"alpha"),
        "dir": Dir(),
        "dir/b.txt": File(b"bravo!"),
        "dir-x.txt": File(b"charlie"),
        "z.txt": File(b"zulu"),
    }


def _size(record: dict[str, Any]) -> int:
    return record["chunk"]["length"] if record.get("_kind") == "chunk" else 0


def sharded_volume(
    cuts: tuple[int, ...] = (2, 4),
    *,
    schema: str = "v1",
    mutate: Callable[
        [dict[str, Any], list[dict[str, Any]], list[list[dict[str, Any]]]], None
    ]
    | None = None,
) -> tuple[Volume, list[str]]:
    """Re-store ``_tree`` as a head plus shards split at ``cuts``; return it and the shard digests."""
    volume = build_volume(_tree())
    entries = [
        r
        for r in (json.loads(line) for line in _manifest_lines(volume))
        if r["_type"] in ("directory", "file", "symlink")
    ]
    entries.sort(key=lambda r: _canonical(r["path"]))
    bounds = [0, *cuts, len(entries)]
    groups = [entries[a:b] for a, b in pairwise(bounds)]
    content_type = MANIFEST_V2 if schema == "v2" else MANIFEST
    shard_headers = [
        {
            "_type": "manifest_header",
            "_kind": "shard",
            "entry_count": len(group),
            "manifest_schema": schema,
            "total_size": sum(_size(r) for r in group),
        }
        for group in groups
    ]
    refs = [
        {
            "_type": "manifest_shard",
            "digest": "",
            "entry_count": len(group),
            "first_path": group[0]["path"],
            "total_size": sum(_size(r) for r in group),
        }
        for group in groups
    ]
    head = {
        "_type": "manifest_header",
        "_kind": "head",
        "entry_count": len(entries),
        "manifest_schema": schema,
        "shards": len(groups),
        "total_size": sum(_size(r) for r in entries),
    }
    group_records = [[h, *g] for h, g in zip(shard_headers, groups, strict=True)]
    if mutate:
        mutate(head, refs, group_records)
    digests = []
    for ref, records in zip(refs, group_records, strict=True):
        digest = volume.put(jsonl(records), content_type, compress=True)
        ref["digest"] = ref["digest"] or digest
        digests.append(digest)
    extra = cast("list[dict[str, Any]]", head.pop("_extra_records", []))
    manifest_records = [head, PROVENANCE, *refs, *extra]
    volume.put_manifest(manifest_records, content_type)
    return volume, digests


def _manifest_lines(volume: Volume) -> list[bytes]:
    from tests.volume_fixtures import full_key

    body, _ = volume.objects[full_key(volume.manifest_digest)]
    return zstd.decompress(body).splitlines()


@posix_only
def test_pull_joins_a_sharded_manifest(tmp_path: Path) -> None:
    volume, digests = sharded_volume()
    services = FakeServices(volume)

    manifest = services.client().fetch_manifest(REF)
    services.client().pull(REF, tmp_path / "out")

    assert [e.path for e in manifest.entries] == [
        "/a.txt",
        "/dir",
        "/dir/b.txt",
        "/dir-x.txt",
        "/z.txt",
    ]
    assert (tmp_path / "out/dir/b.txt").read_bytes() == b"bravo!"
    assert (tmp_path / "out/z.txt").read_bytes() == b"zulu"
    assert len(digests) == 3


def test_a_sharded_v2_manifest_reads_the_same() -> None:
    volume, _ = sharded_volume(schema="v2")

    manifest = FakeServices(volume).client().fetch_manifest(REF)

    assert len(manifest.entries) == 5


def _swap_refs(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    refs[0], refs[1] = refs[1], refs[0]


def _duplicate_digest(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    refs[1]["digest"] = digest_of(b"placeholder")
    refs[2]["digest"] = refs[1]["digest"]


def _head_with_entry(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    head["_extra_records"] = [{"_type": "directory", "mode": "0755", "path": "extra"}]


def _count_mismatch(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    docs[0][0]["entry_count"] += 1


def _total_mismatch(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    head["total_size"] += 1


def _wrong_first_path(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    refs[1]["first_path"] = "elsewhere"


def _shard_count(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    head["shards"] = 2


def _unsorted_shard(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    docs[1][1:] = docs[1][1:][::-1]
    refs[1]["first_path"] = docs[1][1]["path"]


def _shard_marked_head(
    head: dict[str, Any], refs: list[dict[str, Any]], docs: list[list[dict[str, Any]]]
) -> None:
    docs[1][0]["_kind"] = "head"


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        pytest.param(_swap_refs, "strict path order", id="shards-out-of-order"),
        pytest.param(_duplicate_digest, "digest twice", id="digest-twice"),
        pytest.param(_head_with_entry, "carries entries", id="head-with-entry"),
        pytest.param(_count_mismatch, "header counts", id="shard-count-mismatch"),
        pytest.param(_total_mismatch, "do not sum", id="total-mismatch"),
        pytest.param(_wrong_first_path, "the head says", id="first-path-mismatch"),
        pytest.param(_shard_count, "counts 2 shards", id="shards-field-mismatch"),
        pytest.param(_unsorted_shard, "strict path order", id="entries-out-of-order"),
        pytest.param(_shard_marked_head, "is not a shard", id="shard-marked-head"),
    ],
)
def test_a_sharded_manifest_off_contract_is_refused(
    mutation: Callable[..., None], match: str
) -> None:
    volume, _ = sharded_volume(mutate=mutation)

    with pytest.raises(VolumeProtocolError, match=match):
        FakeServices(volume).client().fetch_manifest(REF)


def test_a_missing_shard_object_fails_the_read() -> None:
    from tests.volume_fixtures import full_key

    volume, digests = sharded_volume()
    del volume.objects[full_key(digests[1])]

    with pytest.raises(Exception, match="NoSuchKey|not found|404"):
        FakeServices(volume).client().fetch_manifest(REF)


def test_a_shard_cannot_be_the_volume_version() -> None:
    volume, digests = sharded_volume()
    volume.manifest_digest = digests[0]

    with pytest.raises(VolumeProtocolError, match="shard cannot be"):
        FakeServices(volume).client().fetch_manifest(REF)


def test_parse_manifest_refuses_a_sharded_head() -> None:
    volume, _ = sharded_volume()

    with pytest.raises(VolumeProtocolError, match="sharded"):
        _manifest.parse_manifest(b"\n".join(_manifest_lines(volume)))


def test_a_shard_over_the_cap_is_refused_at_parse() -> None:
    head = {
        "_type": "manifest_header",
        "_kind": "head",
        "entry_count": 0,
        "manifest_schema": "v1",
        "shards": 65,
        "total_size": 0,
    }

    with pytest.raises(VolumeProtocolError, match="off contract"):
        _manifest.parse_manifest_document(jsonl([head]))


def test_a_newer_shard_schema_is_unsupported() -> None:
    head = {
        "_type": "manifest_header",
        "_kind": "head",
        "entry_count": 0,
        "manifest_schema": "v9",
        "shards": 1,
        "total_size": 0,
    }

    with pytest.raises(VolumeUnsupportedError, match="upgrade"):
        _manifest.parse_manifest_document(jsonl([head]))


# --- a chunkmap stored under a chunk Content-Type ---------------------------


def _retype(volume: Volume, old: str, new: str) -> None:
    for key, (body, content_type) in list(volume.objects.items()):
        if content_type.startswith("application/vnd.baseten.bdn." + old):
            volume.objects[key] = (body, content_type.replace(old, new, 1))


_DATA = bytes(range(1, 251)) * 10


@posix_only
def test_pull_reads_a_binary_chunkmap_stored_as_a_chunk(tmp_path: Path) -> None:
    volume = build_volume({"w.bin": File(_DATA, chunk_size=1000, binary=True)})
    _retype(volume, "chunkmap.v2", "chunk.v1")

    FakeServices(volume).client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == _DATA


@posix_only
def test_pull_reads_a_binary_chain_stored_as_chunks(tmp_path: Path) -> None:
    volume = build_volume(
        {"w.bin": File(_DATA, chunk_size=1000, binary=True, segment_entries=2)}
    )
    _retype(volume, "chunkmap.v2", "chunk.v1")

    FakeServices(volume).client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == _DATA


@posix_only
def test_pull_reads_a_jsonl_chunkmap_stored_as_a_chunk(tmp_path: Path) -> None:
    volume = build_volume({"w.bin": File(_DATA, chunk_size=1000)})
    _retype(volume, "chunkmap.v1", "chunk.v1")

    FakeServices(volume).client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == _DATA


def test_a_chunkmap_typed_chunk_v2_is_not_read(tmp_path: Path) -> None:
    volume = build_volume({"w.bin": File(_DATA, chunk_size=1000)})
    _retype(volume, "chunkmap.v1", "chunk.v2")

    with pytest.raises(VolumeUnsupportedError, match="upgrade"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


# --- real-writer fixtures ----------------------------------------------------
# Dumped by the Rust writer at baseten commit cbdbbdf4fa2 with `reason: None` added to
# a RemoteError initializer so the tree compiles; see fixtures/real_writer/README.md.

SINGLE_TOTAL = 16778216
CHAIN_TOTAL = 1099545182208


def test_real_writer_single_segment_parses() -> None:
    segment = _manifest.parse_binary_segment(
        (FIXTURES / "single.seg0.cmap").read_bytes()
    )

    chunks = _manifest.join_binary_chain([segment], SINGLE_TOTAL, sparse=False)

    assert sum(c.length for c in chunks) == SINGLE_TOTAL
    assert segment.next_digest is None


def test_real_writer_hole_segment_parses_as_sparse() -> None:
    segment = _manifest.parse_binary_segment((FIXTURES / "hole.seg0.cmap").read_bytes())

    chunks = _manifest.join_binary_chain([segment], SINGLE_TOTAL, sparse=True)

    assert segment.has_holes
    assert sum(c.length for c in chunks) < SINGLE_TOTAL


def test_real_writer_chain_links_by_blake3_of_the_next_segment() -> None:
    raw = [
        zstd.decompress((FIXTURES / f"chain2.seg{i}.cmap.zst").read_bytes())
        for i in (0, 1)
    ]
    # The writer's encode_chain returns the tail first: seg0 is the 8 MiB tail
    # (continuation, no next), seg1 the head that links to it.
    assert len(raw[0]) == 8 * 1024 * 1024
    segments = [_manifest.parse_binary_segment(data) for data in reversed(raw)]

    chunks = _manifest.join_binary_chain(segments, CHAIN_TOTAL, sparse=False)

    assert segments[0].next_digest == digest_of(raw[0])
    assert segments[1].next_digest is None
    assert sum(c.length for c in chunks) == CHAIN_TOTAL


def test_real_writer_folded_jsonl_chunkmap_parses_with_holes() -> None:
    body = (FIXTURES / "hole.folded.jsonl").read_bytes()

    chunks = _manifest.parse_chunkmap(body, SINGLE_TOTAL, sparse=True)

    assert sum(c.length for c in chunks) < SINGLE_TOTAL
    assert digest_of(body) == (
        "b3:7e63d1ae8d2792249ca9c92fec4aa1a58219b722f59f8617a546f79a03b335c9"
    )
