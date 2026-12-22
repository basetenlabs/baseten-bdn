from __future__ import annotations

import datetime as dt
import io
import json
import os
import shutil
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock, current_thread
from typing import Any

import httpx
import pytest
from baseten.client import AccessToken, AccessTokenOptions

from baseten.bdn.volumes import (
    NamespaceListing,
    Volume,
    VolumeAPIError,
    VolumeClient,
    VolumeClientOptions,
    VolumeConnectionError,
    VolumeDestinationError,
    VolumeEntry,
    VolumeEntryKind,
    VolumeEntryListing,
    VolumeError,
    VolumeFileReader,
    VolumeIntegrityError,
    VolumeListing,
    VolumePathError,
    VolumeProtocolError,
    VolumeRef,
    VolumeRefError,
    VolumeRefLevel,
    VolumeStorageError,
    VolumeUnsupportedError,
    VolumeVersionDetail,
    _client,
    _manifest,
    _s3,
)
from baseten.bdn.volumes._cannery import OriginCredentials
from baseten.bdn.volumes._materialize import ByteBudget
from baseten.bdn.volumes._reader import _StreamingReader
from tests.volume_fixtures import (
    API_HOST,
    API_KEY,
    CANNERY_TOKEN,
    CHUNK,
    MTIME,
    MTIME_NS,
    NAMESPACE,
    ORG_ID,
    PROVENANCE,
    VOLUME,
    Dir,
    FakeServices,
    File,
    Symlink,
    api_version,
    api_volume,
    binary_segment,
    build_volume,
    chunk_record,
    full_key,
    jsonl,
    manifest_header,
    relative_key,
    s3_error,
    zstd,
)
from tests.volume_fixtures import Volume as StoredVolume

VOLUME_REF = f"bdn:{NAMESPACE}/{VOLUME}"
REF = f"{VOLUME_REF}:step-100"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="pull is POSIX only")


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_s3, "backoff_sec", lambda attempt: 0.0)


def file_record(path: str, data: bytes, **extra: Any) -> dict[str, Any]:
    return {
        "_type": "file",
        "_kind": "chunk",
        "mode": "0644",
        "path": path,
        "chunk": chunk_record(data),
        **extra,
    }


def entries(*records: dict[str, Any]) -> tuple[_manifest.PathEntry, ...]:
    return _manifest.parse_manifest(
        jsonl([manifest_header(len(records)), *records])
    ).entries


def pinned(services: FakeServices) -> VolumeRef:
    return VolumeRef(
        namespace=NAMESPACE, volume=VOLUME, digest=services.volume.manifest_digest
    )


# --- refs -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected", "canonical", "level"),
    [
        ("bdn:loops", VolumeRef("loops"), "bdn:loops/", VolumeRefLevel.NAMESPACE),
        ("bdn:loops/", VolumeRef("loops"), "bdn:loops/", VolumeRefLevel.NAMESPACE),
        (
            "bdn:loops/sampler-abc",
            VolumeRef("loops", "sampler-abc"),
            "bdn:loops/sampler-abc",
            VolumeRefLevel.VOLUME,
        ),
        (
            "bdn:Loops/Sampler-ABC:Step_1.0",
            VolumeRef("loops", "sampler-abc", tag="Step_1.0"),
            "bdn:loops/sampler-abc:Step_1.0",
            VolumeRefLevel.POINT,
        ),
        (
            "bdn:loops/vol@B3:ABCDEF012345",
            VolumeRef("loops", "vol", digest="b3:abcdef012345"),
            "bdn:loops/vol@b3:abcdef012345",
            VolumeRefLevel.POINT,
        ),
        (
            "bdn:loops/vol@abcdef",
            VolumeRef("loops", "vol", digest="abcdef"),
            "bdn:loops/vol@abcdef",
            VolumeRefLevel.POINT,
        ),
        (
            "bdn:loops/vol/",
            VolumeRef("loops", "vol", path="/"),
            "bdn:loops/vol/",
            VolumeRefLevel.PATH,
        ),
        (
            "bdn:loops/vol:tag/config/x.json",
            VolumeRef("loops", "vol", tag="tag", path="/config/x.json"),
            "bdn:loops/vol:tag/config/x.json",
            VolumeRefLevel.PATH,
        ),
        (
            "bdn:loops/vol/a%20b/c/",
            VolumeRef("loops", "vol", path="/a b/c"),
            "bdn:loops/vol/a%20b/c",
            VolumeRefLevel.PATH,
        ),
    ],
)
def test_volume_ref_parses_and_renders_the_shared_grammar(
    text: str, expected: VolumeRef, canonical: str, level: VolumeRefLevel
) -> None:
    parsed = VolumeRef.parse(text)
    assert parsed == expected
    assert str(parsed) == canonical
    assert parsed.level is level
    assert VolumeRef.parse(canonical) == parsed


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("loops/vol", "begins with"),
        ("bdn://loops/vol", "bdn:// is not supported"),
        ("bdn+obj://loops/manifest@b3:00", "object refs"),
        ("bdn:loops:tag/vol", "takes no selector"),
        ("bdn:l/vol", "2 to 256"),
        ("bdn:1oops/vol", "begin with a letter"),
        ("bdn:lo_ops/vol", "letters, digits, and hyphens"),
        ("bdn:resolve/vol", "reserved"),
        ("bdn:loops/objects", "reserved"),
        ("bdn:loops/vol:", "no tag"),
        ("bdn:loops/vol:-bad", "tag"),
        ("bdn:loops/vol:a:b", "tag"),
        ("bdn:loops/vol@", "no digest"),
        ("bdn:loops/vol@b3:", "no digest"),
        ("bdn:loops/vol@xyz", "not hex"),
        ("bdn:loops/vol@" + "a" * 65, "longer than 64"),
        ("bdn:loops/vol/a//b", "empty segment"),
        ("bdn:loops/vol/a/../b", "not allowed"),
        ("bdn:loops/vol/%2e%2e", "not allowed"),
        ("bdn:loops/vol/a%2Fb", "decodes to a slash"),
    ],
)
def test_volume_ref_rejects_malformed_refs(text: str, match: str) -> None:
    with pytest.raises(VolumeRefError, match=match) as raised:
        VolumeRef.parse(text)
    assert isinstance(raised.value, VolumeError) and isinstance(
        raised.value, ValueError
    )


def test_volume_ref_constructor_checks_consistency() -> None:
    with pytest.raises(VolumeRefError, match="both a tag and a digest"):
        VolumeRef("loops", "vol", tag="t", digest="ab")
    with pytest.raises(VolumeRefError, match="no volume"):
        VolumeRef("loops", path="/x")


def test_volume_ref_pinned_shorthand_and_paths() -> None:
    full = "b3:" + "ab" * 32
    ref = VolumeRef.parse("bdn:loops/vol:tag/config")
    assert ref.pinned(full) == VolumeRef("loops", "vol", digest=full)
    assert ref.pinned("AB" * 32).digest == full
    with pytest.raises(VolumeRefError, match="full"):
        ref.pinned("abcdef")
    assert ref.pinned(full).shorthand() == "bdn:loops/vol@" + "ab" * 6
    assert ref.shorthand() == str(ref)
    assert ref.without_path() == VolumeRef("loops", "vol", tag="tag")
    assert ref.with_path("/weights/model.bin").path == "/weights/model.bin"
    assert ref.with_path("/").path == "/"


# --- SigV4 and object URLs --------------------------------------------------


def test_sigv4_matches_the_published_aws_vector() -> None:
    credentials = OriginCredentials(
        endpoint="",
        region="us-east-1",
        bucket="examplebucket",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    )
    headers = _s3.sigv4_headers(
        method="GET",
        url="https://examplebucket.s3.amazonaws.com/test.txt",
        headers={"Range": "bytes=0-9"},
        credentials=credentials,
        now=dt.datetime(2013, 5, 24, tzinfo=dt.UTC),
        payload_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )
    assert headers["Authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )


def test_sigv4_signs_the_session_token_and_the_host_httpx_sends() -> None:
    credentials = OriginCredentials(
        endpoint="https://minio.test:443",
        region="us-west-2",
        bucket="b",
        access_key_id="ASIA",
        secret_access_key="s",
        session_token="tok",
    )
    url = _s3.object_url(credentials, "k")
    when = dt.datetime(2026, 9, 15, tzinfo=dt.UTC)
    headers = _s3.sigv4_headers(
        method="GET", url=url, headers={}, credentials=credentials, now=when
    )
    assert headers["x-amz-security-token"] == "tok"
    assert (
        httpx.Client().build_request("GET", url, headers=headers).headers["host"]
        == "minio.test"
    )
    resigned = _s3.sigv4_headers(
        method="GET",
        url="https://minio.test/b/k",
        headers={},
        credentials=credentials,
        now=when,
    )
    assert resigned["Authorization"] == headers["Authorization"]


def test_object_url_is_accelerated_on_aws_and_path_style_elsewhere() -> None:
    aws = OriginCredentials(
        endpoint="", region="r", bucket="b", access_key_id="a", secret_access_key="s"
    )
    minio = OriginCredentials(
        endpoint="http://minio:9000/",
        region="r",
        bucket="b",
        access_key_id="a",
        secret_access_key="s",
    )
    assert (
        _s3.object_url(aws, "bdn/o/n/objects/b3/aa/bb/cc")
        == "https://b.s3-accelerate.amazonaws.com/bdn/o/n/objects/b3/aa/bb/cc"
    )
    assert _s3.object_url(minio, "bdn/o/n/x") == "http://minio:9000/b/bdn/o/n/x"


def test_decode_object_verifies_kind_encoding_and_digest() -> None:
    data = b"hello world" * 100
    digest = _s3.digest_of(data)
    assert (
        _s3.decode_object(data, CHUNK, expected_kind="chunk", expected_digest=digest)
        == data
    )
    assert (
        _s3.decode_object(
            zstd.compress(data),
            CHUNK + "+zstd",
            expected_kind="chunk",
            expected_digest=digest,
        )
        == data
    )
    with pytest.raises(VolumeProtocolError, match="expected a manifest"):
        _s3.decode_object(data, CHUNK, expected_kind="manifest", expected_digest=digest)
    with pytest.raises(VolumeProtocolError, match="unknown Content-Type"):
        _s3.decode_object(data, None, expected_kind="chunk", expected_digest=digest)
    with pytest.raises(VolumeProtocolError, match="unknown encoding"):
        _s3.decode_object(
            data, CHUNK + "+gzip", expected_kind="chunk", expected_digest=digest
        )
    with pytest.raises(VolumeIntegrityError, match="does not match"):
        _s3.decode_object(
            data, CHUNK, expected_kind="chunk", expected_digest="b3:" + "0" * 64
        )
    with pytest.raises(VolumeIntegrityError, match="not valid zstd"):
        _s3.decode_object(
            b"not zstd", CHUNK + "+zstd", expected_kind="chunk", expected_digest=digest
        )


# --- manifest parsing -------------------------------------------------------


def test_parse_manifest_accepts_any_record_order_and_skips_provenance() -> None:
    manifest = _manifest.parse_manifest(
        jsonl(
            [
                file_record("a/x", b"x", mtime=MTIME),
                PROVENANCE,
                {"_type": "directory", "mode": "0755", "path": "a"},
                manifest_header(2, 1),
            ]
        )
    )
    assert [entry.clean_path for entry in manifest.entries] == ["a/x", "a"]
    assert manifest.entries[0].mtime_ns == MTIME_NS
    assert manifest.entries[0].mtime_datetime == dt.datetime(
        2026, 9, 15, 12, 34, 56, 123456, tzinfo=dt.UTC
    )
    public = manifest.public_entries()
    assert [e.path for e in public] == ["/a", "/a/x"], "path order, slash-prefixed"
    assert public[1].mtime == manifest.entries[0].mtime_datetime


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        ([file_record("a", b"x")], "no manifest_header"),
        (
            [manifest_header(1), {"_type": "hologram", "path": "a"}],
            "line 2 is off contract",
        ),
        (
            [
                manifest_header(1),
                {"_type": "file", "_kind": "chunk", "mode": "0644", "path": "a"},
            ],
            "chunk",
        ),
        (
            [
                manifest_header(1),
                {
                    "_type": "file",
                    "_kind": "chunk",
                    "mode": "0644",
                    "path": "a",
                    "chunk": chunk_record(b"x", offset=8),
                },
            ],
            "chunk offset 8",
        ),
        ([manifest_header(1), file_record("a", b"x", mtime="yesterday")], "RFC 3339"),
        ([manifest_header(1), manifest_header(1)], "two headers"),
    ],
    ids=[
        "no-header",
        "unknown-type",
        "missing-chunk",
        "chunk-offset",
        "bad-mtime",
        "two-headers",
    ],
)
def test_parse_manifest_rejects_off_contract_documents(
    lines: list[dict[str, Any]], match: str
) -> None:
    with pytest.raises(VolumeProtocolError, match=match):
        _manifest.parse_manifest(jsonl(lines))


def test_slabmap_records_are_unsupported_not_malformed() -> None:
    with pytest.raises(VolumeUnsupportedError, match="slabmap"):
        _manifest.parse_manifest(
            jsonl(
                [
                    manifest_header(1),
                    {
                        "_type": "file",
                        "_kind": "slabmap",
                        "mode": "0644",
                        "path": "big.bin",
                    },
                ]
            )
        )


def test_parse_chunkmap_requires_contiguous_chunks_summing_to_the_file_size() -> None:
    def chunk(offset: int, length: int) -> dict[str, Any]:
        digest = "b3:" + "ab" * 32
        return {
            "_type": "chunk",
            "digest": digest,
            "length": length,
            "offset": offset,
            "target": {"relative_key": relative_key(digest)},
        }

    def header(count: int, size: int = 10) -> dict[str, Any]:
        return {"_type": "chunkmap_header", "chunk_count": count, "file_size": size}

    assert [
        c.offset
        for c in _manifest.parse_chunkmap(
            jsonl([header(2), chunk(0, 6), chunk(6, 4)]), 10
        )
    ] == [0, 6]
    with pytest.raises(VolumeProtocolError, match="not contiguous"):
        _manifest.parse_chunkmap(jsonl([header(2), chunk(0, 5), chunk(6, 4)]), 10)
    with pytest.raises(VolumeProtocolError, match="sum to 9"):
        _manifest.parse_chunkmap(jsonl([header(2), chunk(0, 5), chunk(5, 4)]), 10)
    with pytest.raises(VolumeProtocolError, match="does not match the file record"):
        _manifest.parse_chunkmap(jsonl([header(2), chunk(0, 6), chunk(6, 4)]), 11)


def _jsonl_hole(**fields: Any) -> dict[str, Any]:
    return {"_type": "chunk", "hole": True, "length": 4, "offset": 6, **fields}


def _jsonl_data_chunk(offset: int, length: int, **fields: Any) -> dict[str, Any]:
    digest = "b3:" + "ab" * 32
    return {
        "_type": "chunk",
        "digest": digest,
        "length": length,
        "offset": offset,
        "target": {"relative_key": relative_key(digest)},
        **fields,
    }


def _hole_chunkmap(*records: dict[str, Any]) -> bytes:
    header = {"_type": "chunkmap_header", "chunk_count": len(records), "file_size": 10}
    return jsonl([header, *records])


def test_parse_chunkmap_reads_hole_records_and_returns_only_data_chunks() -> None:
    body = _hole_chunkmap(_jsonl_data_chunk(0, 6), _jsonl_hole())
    chunks = _manifest.parse_chunkmap(body, 10, sparse=True)
    assert [(c.offset, c.length) for c in chunks] == [(0, 6)]


def test_parse_chunkmap_hole_records_ignore_unknown_fields() -> None:
    # A field a later writer adds to hole records must not fail released clients.
    body = _hole_chunkmap(_jsonl_data_chunk(0, 6), _jsonl_hole(future_field=1))
    chunks = _manifest.parse_chunkmap(body, 10, sparse=True)
    assert [(c.offset, c.length) for c in chunks] == [(0, 6)]


def test_parse_chunkmap_holes_must_match_the_sparse_flag() -> None:
    body = _hole_chunkmap(_jsonl_data_chunk(0, 6), _jsonl_hole())
    with pytest.raises(VolumeProtocolError, match="not marked sparse"):
        _manifest.parse_chunkmap(body, 10)
    plain = _hole_chunkmap(_jsonl_data_chunk(0, 10))
    with pytest.raises(VolumeProtocolError, match="marked sparse"):
        _manifest.parse_chunkmap(plain, 10, sparse=True)


@pytest.mark.parametrize(
    "bad",
    [
        {"hole": False, "digest": None, "target": None},  # hole:false, no digest
        {"digest": None},  # data chunk with a null digest
        {"length": 0},  # zero-length hole
    ],
)
def test_parse_chunkmap_rejects_malformed_hole_records(bad: dict[str, Any]) -> None:
    if bad.get("hole") is False or bad == {"digest": None}:
        record = {"_type": "chunk", "length": 4, "offset": 6, **bad}
    else:
        record = _jsonl_hole(**bad)
    body = _hole_chunkmap(_jsonl_data_chunk(0, 6), record)
    with pytest.raises(VolumeProtocolError, match="off contract"):
        _manifest.parse_chunkmap(body, 10, sparse=True)


# --- containment and selection ----------------------------------------------


def symlink(path: str, target: str) -> dict[str, Any]:
    return {"_type": "symlink", "mode": "0777", "path": path, "target": target}


def directory(path: str, mode: str = "0755") -> dict[str, Any]:
    return {"_type": "directory", "mode": mode, "path": path}


@pytest.mark.parametrize(
    ("records", "match"),
    [
        ([file_record("../escape", b"x")], "escapes the volume root"),
        ([file_record("a/./b", b"x")], "not normalized"),
        ([file_record("a", b"x"), file_record("a", b"y")], "appears twice"),
        (
            [file_record("f", b"x"), file_record("f/child", b"y")],
            "nested beneath the non-directory",
        ),
        ([symlink("l", "../../etc/passwd")], "escapes the volume root"),
        ([symlink("l", "")], "empty target"),
        ([symlink("a", "b"), symlink("b", "a")], "longer than 40 hops"),
        (
            [directory("a"), symlink("a/up", ".."), symlink("x", "a/up/../secret")],
            "escapes the volume root",
        ),
        (
            [
                directory("a"),
                symlink("a/up", ".."),
                symlink("a/esc", "up/../../marker"),
            ],
            "escapes the volume root",
        ),
    ],
    ids=[
        "dotdot",
        "dot-segment",
        "duplicate",
        "under-file",
        "link-escape",
        "empty-target",
        "loop",
        "chased-dotdot",
        "chased-dotdot-relative",
    ],
)
def test_containment_gate_rejects_escapes_before_any_write(
    records: list[dict[str, Any]], match: str
) -> None:
    with pytest.raises(VolumePathError, match=match):
        _manifest.ContainedPaths(entries(*records))


def test_containment_gate_renders_symlink_targets_relative_to_the_link() -> None:
    contained = _manifest.ContainedPaths(
        entries(
            directory("models/a"),
            symlink("models/a/current", "/models/b/weights.bin"),
            symlink("top", "/models/a"),
            symlink("models/a/root", "/"),
            symlink("rootlink", "/"),
        )
    )

    def rendered(path: str) -> str:
        entry = contained.by_path[path]
        assert isinstance(entry, _manifest.SymlinkEntry)
        return contained.rendered_symlink_target(entry)

    assert rendered("models/a/current") == "../b/weights.bin"
    assert rendered("top") == "models/a"
    assert rendered("models/a/root") == "../.."
    assert rendered("rootlink") == "."


def test_select_paths_matches_on_slash_boundaries_and_keeps_recorded_ancestors() -> (
    None
):
    tree = entries(
        directory("a", "0555"),
        directory("a/b"),
        file_record("a/b/x", b"1"),
        file_record("a/bb", b"2"),
        file_record("c", b"3"),
    )
    assert _manifest.select_paths(tree, []) is None
    assert _manifest.select_paths(tree, ["/"]) is None
    assert _manifest.select_paths(tree, ["a/b"]) == {"a", "a/b", "a/b/x"}
    assert _manifest.select_paths(tree, ["/a/b/", "c"]) == {"a", "a/b", "a/b/x", "c"}
    with pytest.raises(VolumePathError, match="matches no entry"):
        _manifest.select_paths(tree, ["a/nope"])


# --- pull -------------------------------------------------------------------


def sample_tree() -> dict[str, File | Dir | Symlink]:
    big = bytes(range(256)) * 64  # 16 KiB, split into 6 chunks below
    return {
        "adapter": Dir(mtime=MTIME),
        "adapter/config.json": File(b'{"r": 16}\n', compress=True, mtime=MTIME),
        "adapter/empty.marker": File(b""),
        "adapter/weights.bin": File(big, chunk_size=3000),
        "adapter/sub": Dir(mode="0555"),
        "adapter/sub/note.txt": File(b"read-only dir child\n", mode="0600"),
        "adapter/latest": Symlink("weights.bin"),
        "adapter/abs": Symlink("/adapter/config.json"),
        "adapter/hardlink-a": File(b"shared inode\n", link_group=7),
        "adapter/hardlink-b": File(b"shared inode\n", link_group=7),
    }


SAMPLE_BYTES = 10 + 0 + 16384 + 20 + 13
# The manifest total counts every file record, both hardlink members included.
SAMPLE_TOTAL_SIZE = SAMPLE_BYTES + 13
SAMPLE_OBJECT_GETS = (
    1 + 1 + 1 + 6 + 1 + 1
)  # manifest, chunkmap, config, weights x6, note, hardlink-a


def assert_sample_tree(dest: Path) -> None:
    assert (dest / "adapter/config.json").read_bytes() == b'{"r": 16}\n'
    assert (dest / "adapter/empty.marker").read_bytes() == b""
    assert (dest / "adapter/weights.bin").read_bytes() == bytes(range(256)) * 64
    assert (dest / "adapter/sub/note.txt").read_bytes() == b"read-only dir child\n"
    assert stat.S_IMODE((dest / "adapter/sub").stat().st_mode) == 0o555
    assert stat.S_IMODE((dest / "adapter/sub/note.txt").stat().st_mode) == 0o600
    assert stat.S_IMODE((dest / "adapter/config.json").stat().st_mode) == 0o644
    assert os.readlink(dest / "adapter/latest") == "weights.bin"
    assert os.readlink(dest / "adapter/abs") == "config.json"
    assert (dest / "adapter/hardlink-a").stat().st_ino == (
        dest / "adapter/hardlink-b"
    ).stat().st_ino
    # mtime restored on the file and on the directory, after its children were created.
    assert (dest / "adapter/config.json").stat().st_mtime_ns == MTIME_NS
    assert (dest / "adapter").stat().st_mtime_ns == MTIME_NS


@posix_only
def test_pull_materializes_the_tree_and_talks_to_all_three_services(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "ckpt"

    result = services.client().pull(REF, dest)

    assert_sample_tree(dest)
    assert result.version_ref == pinned(services)
    assert (
        str(result.version_ref)
        == f"bdn:{NAMESPACE}/{VOLUME}@{services.volume.manifest_digest}"
    )
    assert (result.file_count, result.selected_file_count, result.total_file_count) == (
        6,
        6,
        6,
    )
    assert result.bytes_written == SAMPLE_BYTES
    assert result.chunks_fetched == SAMPLE_OBJECT_GETS - 2, (
        "all but manifest and chunkmap"
    )
    assert result.dest_dir == dest
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt"], (
        "no staging directory left behind"
    )

    (token_request,) = services.token_requests()
    assert token_request.headers["authorization"] == f"Bearer {API_KEY}"
    assert token_request.url.path == "/v1/volumes/token"
    assert json.loads(token_request.content) == {
        "scopes": ["PULL"],
        "namespaces": [NAMESPACE],
        "volumes": [VOLUME],
    }
    (resolve_request,) = services.resolve_requests()
    assert resolve_request.headers["authorization"] == f"Bearer {CANNERY_TOKEN}"
    assert resolve_request.url.params["ref"] == f"bdn:{NAMESPACE}/{VOLUME}:step-100"
    s3 = services.s3_requests()
    assert len(s3) == SAMPLE_OBJECT_GETS
    for request in s3:
        assert request.headers["authorization"].startswith(
            "AWS4-HMAC-SHA256 Credential=ASIA1/"
        )
        assert request.headers["x-amz-security-token"] == "sts-session-token"
        assert request.url.path.startswith(f"/bdn/{ORG_ID}/{NAMESPACE}/objects/b3/")


@posix_only
def test_pull_narrows_by_ref_path_and_include_without_moving_entries(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(sample_tree()))

    result = services.client().pull(
        f"{REF}/adapter/sub", tmp_path / "out", include=["adapter/config.json"]
    )

    assert sorted(
        p.relative_to(tmp_path / "out").as_posix()
        for p in (tmp_path / "out").rglob("*")
    ) == [
        "adapter",
        "adapter/config.json",
        "adapter/sub",
        "adapter/sub/note.txt",
    ]
    assert stat.S_IMODE((tmp_path / "out/adapter/sub").stat().st_mode) == 0o555, (
        "recorded mode of the narrowing's ancestor"
    )
    assert (result.file_count, result.selected_file_count, result.total_file_count) == (
        2,
        2,
        6,
    )
    assert result.version_ref.path is None, "the version ref carries no path"
    assert len(services.s3_requests()) == 1 + 1 + 1
    with pytest.raises(VolumePathError, match="matches no entry"):
        services.client().pull(REF, tmp_path / "out2", include=["adapter/missing"])
    assert not (tmp_path / "out2").exists()


def tree_of(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


@posix_only
def test_strip_prefix_lands_a_directory_ref_directly_below_dest(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "out"

    result = services.client().pull(f"{REF}/adapter", dest, strip_prefix=True)

    assert tree_of(dest) == [
        "abs",
        "config.json",
        "empty.marker",
        "hardlink-a",
        "hardlink-b",
        "latest",
        "sub",
        "sub/note.txt",
        "weights.bin",
    ]
    assert (dest / "weights.bin").read_bytes() == bytes(range(256)) * 64
    assert os.readlink(dest / "latest") == "weights.bin"
    assert os.readlink(dest / "abs") == "config.json", "absolute target re-rooted"
    assert (dest / "hardlink-a").stat().st_ino == (dest / "hardlink-b").stat().st_ino
    assert stat.S_IMODE((dest / "sub").stat().st_mode) == 0o555
    assert (dest / "config.json").stat().st_mtime_ns == MTIME_NS
    assert (result.file_count, result.total_file_count) == (6, 6)
    assert result.version_ref == pinned(services)
    assert [p.name for p in tmp_path.iterdir()] == ["out"], "staged, then renamed"


@posix_only
def test_strip_prefix_elides_the_directories_above_a_nested_ref(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(sample_tree()))

    services.client().pull(f"{REF}/adapter/sub", tmp_path / "out", strip_prefix=True)

    assert tree_of(tmp_path / "out") == ["note.txt"]
    assert (tmp_path / "out/note.txt").read_bytes() == b"read-only dir child\n"
    assert stat.S_IMODE((tmp_path / "out/note.txt").stat().st_mode) == 0o600


@posix_only
@pytest.mark.parametrize(
    ("path", "name"), [("adapter/config.json", "config.json"), ("top.txt", "top.txt")]
)
def test_strip_prefix_lands_a_file_ref_by_its_basename(
    tmp_path: Path, path: str, name: str
) -> None:
    tree = sample_tree()
    tree["top.txt"] = File(b"at the root\n")
    services = FakeServices(build_volume(tree))

    result = services.client().pull(
        f"{REF}/{path}", tmp_path / "out", strip_prefix=True
    )

    assert tree_of(tmp_path / "out") == [name]
    assert result.file_count == 1


@posix_only
def test_strip_prefix_of_directories_no_record_describes_and_empty_ones(
    tmp_path: Path,
) -> None:
    services = FakeServices(
        build_volume({"a/b/c.txt": File(b"c"), "e": Dir(), "e/f": Dir(mode="0700")})
    )
    volumes = services.client()

    volumes.pull(f"{REF}/a", tmp_path / "implied", strip_prefix=True)
    volumes.pull(f"{REF}/e", tmp_path / "empty-child", strip_prefix=True)
    volumes.pull(f"{REF}/e/f", tmp_path / "empty", strip_prefix=True)

    assert tree_of(tmp_path / "implied") == ["b", "b/c.txt"]
    assert tree_of(tmp_path / "empty-child") == ["f"]
    assert stat.S_IMODE((tmp_path / "empty-child/f").stat().st_mode) == 0o700
    assert (tmp_path / "empty").is_dir() and tree_of(tmp_path / "empty") == []


@posix_only
@pytest.mark.parametrize("ref", [REF, f"{REF}/", VOLUME_REF])
def test_strip_prefix_needs_a_path_on_the_ref(tmp_path: Path, ref: str) -> None:
    services = FakeServices(build_volume(sample_tree()))
    with pytest.raises(VolumeRefError, match="names no path for strip_prefix"):
        services.client().pull(ref, tmp_path / "out", strip_prefix=True)
    assert services.requests == [], "refused before any request"


@posix_only
@pytest.mark.parametrize(
    ("tree", "ref_path", "include", "match"),
    [
        (
            None,
            "adapter/sub",
            ["adapter/config.json"],
            r"/adapter/config.json is outside /adapter/sub",
        ),
        (
            None,
            "adapter/config.json",
            ["adapter/sub"],
            "is outside /adapter/config.json",
        ),
        (None, "adapter/latest", [], "is a symlink"),
        (
            {"a": Dir(), "a/up": Symlink("../b"), "b": File(b"b")},
            "a",
            [],
            r"symlink /a/up points at /b, which is outside /a",
        ),
        (
            {"a": Dir(), "a/abs": Symlink("/b"), "b": File(b"b")},
            "a",
            [],
            r"symlink /a/abs points at /b, which is outside /a",
        ),
    ],
)
def test_strip_prefix_refuses_what_it_has_no_place_for_before_writing(
    tmp_path: Path,
    tree: dict[str, File | Dir | Symlink] | None,
    ref_path: str,
    include: list[str],
    match: str,
) -> None:
    services = FakeServices(build_volume(tree or sample_tree()))

    with pytest.raises(VolumePathError, match=match):
        services.client().pull(
            f"{REF}/{ref_path}", tmp_path / "out", include=include, strip_prefix=True
        )

    assert list(tmp_path.iterdir()) == []
    assert len(services.s3_requests()) == 1, "only the manifest was read"


@posix_only
def test_strip_prefix_rewrites_links_that_stay_inside_the_ref_path(
    tmp_path: Path,
) -> None:
    services = FakeServices(
        build_volume(
            {
                "a": Dir(),
                "a/x": File(b"x"),
                "a/sub": Dir(),
                "a/sub/up": Symlink("../x"),
                "a/sub/root": Symlink("/a"),
                "a/sub/detour": Symlink("../../a/x"),
            }
        )
    )

    services.client().pull(f"{REF}/a", tmp_path / "out", strip_prefix=True)

    out = tmp_path / "out"
    assert os.readlink(out / "sub/up") == "../x"
    assert os.readlink(out / "sub/root") == ".."
    assert os.readlink(out / "sub/detour") == "../x", "no longer climbs above dest"
    assert (out / "sub/detour").read_bytes() == b"x"


@posix_only
def test_strip_prefix_with_overwrite_writes_in_place(tmp_path: Path) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "unrelated.txt").write_bytes(b"keep")
    (dest / "config.json").write_bytes(b"stale")

    services.client().pull(f"{REF}/adapter", dest, overwrite=True, strip_prefix=True)

    assert (dest / "config.json").read_bytes() == b'{"r": 16}\n'
    assert (dest / "unrelated.txt").read_bytes() == b"keep"


@posix_only
def test_failed_strip_prefix_pull_leaves_nothing(tmp_path: Path) -> None:
    volume = build_volume(sample_tree())
    volume.objects[full_key(_s3.digest_of(b"read-only dir child\n"))] = (
        b"tampered",
        CHUNK,
    )

    with pytest.raises(VolumeIntegrityError):
        FakeServices(volume).client().pull(
            f"{REF}/adapter", tmp_path / "out", strip_prefix=True
        )

    assert list(tmp_path.iterdir()) == []


@posix_only
def test_pull_refuses_a_non_empty_destination_unless_overwrite(tmp_path: Path) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "ckpt"
    dest.mkdir()
    (dest / "stale.txt").write_bytes(b"old")

    with pytest.raises(VolumeDestinationError, match="not empty"):
        services.client().pull(REF, dest)
    assert services.requests == [], "refused before any request"

    services.client().pull(REF, dest, overwrite=True)
    assert_sample_tree(dest)
    assert (dest / "stale.txt").read_bytes() == b"old", (
        "files the volume does not describe are left alone"
    )


@posix_only
def test_pull_into_an_empty_existing_directory_is_still_staged(tmp_path: Path) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "ckpt"
    dest.mkdir()

    services.client().pull(REF, dest)

    assert_sample_tree(dest)
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt"]


@posix_only
def test_overwrite_pull_replaces_hardlinks_and_survives_read_only_dirs(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "ckpt"
    FakeServices(build_volume(sample_tree())).client().pull(REF, dest)

    changed = sample_tree()
    changed["adapter/hardlink-a"] = File(b"AAAA")
    changed["adapter/hardlink-b"] = File(b"BBBB")
    changed["adapter/sub/new.txt"] = File(b"new child in a 0555 dir\n")
    services = FakeServices(build_volume(changed))

    result = services.client().pull(REF, dest, overwrite=True)

    assert (dest / "adapter/hardlink-a").read_bytes() == b"AAAA"
    assert (dest / "adapter/hardlink-b").read_bytes() == b"BBBB"
    assert (dest / "adapter/hardlink-a").stat().st_nlink == 1
    assert (dest / "adapter/sub/new.txt").read_bytes() == b"new child in a 0555 dir\n"
    assert stat.S_IMODE((dest / "adapter/sub").stat().st_mode) == 0o555
    assert result.file_count == 7


@posix_only
def test_overwrite_pull_replaces_stale_symlinks_instead_of_following_them(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    dest = tmp_path / "ckpt"
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"do not touch")
    (dest / "adapter").mkdir(parents=True)
    os.symlink(outside, dest / "adapter/config.json")
    os.symlink(tmp_path / "elsewhere", dest / "adapter/sub")

    services.client().pull(REF, dest, overwrite=True)

    assert outside.read_bytes() == b"do not touch"
    assert not (dest / "adapter/config.json").is_symlink()
    assert (dest / "adapter/sub").is_dir() and not (dest / "adapter/sub").is_symlink()
    assert_sample_tree(dest)


@posix_only
def test_failed_pull_into_a_new_directory_leaves_nothing(tmp_path: Path) -> None:
    volume = build_volume(sample_tree())
    volume.objects[full_key(_s3.digest_of(b"read-only dir child\n"))] = (
        b"tampered",
        CHUNK,
    )

    with pytest.raises(VolumeIntegrityError):
        FakeServices(volume).client().pull(REF, tmp_path / "ckpt")

    assert list(tmp_path.iterdir()) == []


@posix_only
def test_pull_into_a_path_whose_parent_is_a_file_is_a_destination_error(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume({"a": Dir(), "a/b": File(b"x")}))
    dest = tmp_path / "ckpt"
    dest.mkdir()
    (dest / "a").write_bytes(b"a file, not a directory")

    with pytest.raises(VolumeDestinationError, match="is not a directory"):
        services.client().pull(REF, dest, overwrite=True)


@posix_only
def test_pull_refuses_when_the_disk_is_too_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    monkeypatch.setattr(
        _client.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100, 90, 10)
    )

    with pytest.raises(VolumeDestinationError, match="nothing was written"):
        services.client().pull(REF, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()
    assert len(services.s3_requests()) == 1, "only the manifest was read"


@posix_only
def test_empty_files_cost_no_object_read(tmp_path: Path) -> None:
    services = FakeServices(build_volume({"a": File(b""), "b": File(b"")}))
    services.client().pull(REF, tmp_path / "out")
    assert (tmp_path / "out/a").read_bytes() == b"" and (
        tmp_path / "out/b"
    ).read_bytes() == b""
    assert len(services.s3_requests()) == 1


def test_fetch_manifest_reads_only_the_manifest_and_pins_the_version() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()

    manifest = volumes.fetch_manifest(REF)
    assert manifest.version_ref == pinned(services)
    assert manifest.version_ref.level is VolumeRefLevel.POINT
    assert (manifest.entry_count, manifest.total_size) == (10, SAMPLE_TOTAL_SIZE)
    assert [e.path for e in manifest.entries][:4] == [
        "/adapter",
        "/adapter/abs",
        "/adapter/config.json",
        "/adapter/empty.marker",
    ]
    by_path = {e.path: e for e in manifest.entries}
    assert (
        by_path["/adapter/latest"].kind is VolumeEntryKind.SYMLINK
        and by_path["/adapter/latest"].link_target == "weights.bin"
    )
    assert by_path["/adapter/weights.bin"].size == 16384
    assert by_path["/adapter/config.json"].mtime == dt.datetime(
        2026, 9, 15, 12, 34, 56, 123456, tzinfo=dt.UTC
    )
    assert len(services.s3_requests()) == 1, "only the manifest object is read"

    narrowed = volumes.fetch_manifest(f"{REF}/adapter/sub")
    assert [e.path for e in narrowed.entries] == [
        "/adapter",
        "/adapter/sub",
        "/adapter/sub/note.txt",
    ]
    assert (narrowed.entry_count, narrowed.total_size) == (10, SAMPLE_TOTAL_SIZE), (
        "counts describe the whole version"
    )


def test_namespace_refs_are_refused_for_volume_operations() -> None:
    with pytest.raises(VolumeRefError, match="names a namespace"):
        FakeServices(build_volume({})).client().fetch_manifest("bdn:loops")


def test_expired_token_is_minted_again() -> None:
    services = FakeServices(build_volume({}), token_expires_in=dt.timedelta(minutes=4))
    volumes = services.client()
    volumes.fetch_manifest(REF)
    volumes.fetch_manifest(REF)
    assert len(services.token_requests()) == 2


def test_cached_volume_token_is_available_during_another_mint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = FakeServices(build_volume({}))
    mint_started = Event()
    release_mint = Event()
    handle = services.handle

    def stall_other_volume_mint(request: httpx.Request) -> httpx.Response:
        if request.url.host == API_HOST and json.loads(request.content)["volumes"] == [
            "other-volume"
        ]:
            mint_started.set()
            assert release_mint.wait(timeout=10), "test did not release the mint"
        return handle(request)

    monkeypatch.setattr(services, "handle", stall_other_volume_mint)
    other_ref = f"bdn:{NAMESPACE}/other-volume:step-100"
    with services.client(close_http_client_on_close=True) as volumes:
        cached_manifest = volumes.fetch_manifest(REF)
        with ThreadPoolExecutor(max_workers=2) as pool:
            mint = pool.submit(volumes.fetch_manifest, other_ref)
            try:
                assert mint_started.wait(timeout=5), "mint did not start"
                cached = pool.submit(volumes.fetch_manifest, REF)
                assert cached.result(timeout=5) == cached_manifest
            finally:
                release_mint.set()
            mint.result(timeout=5)

    assert len(services.token_requests()) == 2


class _CountingCredentials:
    """Returns a new short-lived Baseten token on every call."""

    def __init__(self) -> None:
        self.calls = 0

    def access_token(self, options: AccessTokenOptions) -> AccessToken:
        self.calls += 1
        return AccessToken(
            token=f"baseten-token-{self.calls}",
            expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10),
        )


def test_credentials_mint_each_volume_token_with_a_new_baseten_token() -> None:
    services = FakeServices(build_volume({}), token_expires_in=dt.timedelta(minutes=4))
    volumes = VolumeClient(
        base_url_override=f"https://{API_HOST}",
        http_client_override=services.http_client(),
        management_client_override=services.management_client(_CountingCredentials()),
    )
    volumes.fetch_manifest(REF)
    volumes.fetch_manifest(REF)
    assert [
        request.headers["authorization"] for request in services.token_requests()
    ] == ["Bearer baseten-token-1", "Bearer baseten-token-2"]


class _ReplacingCredentials:
    """Keeps one Baseten token until it is refused, then returns a new one."""

    def __init__(self) -> None:
        self.generation = 1

    def access_token(self, options: AccessTokenOptions) -> AccessToken:
        if options.refused_token == self._current():
            self.generation += 1
        return AccessToken(
            token=self._current(),
            expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10),
        )

    def _current(self) -> str:
        return f"baseten-token-{self.generation}"


def test_a_refused_access_token_is_replaced_and_the_mint_retried_once() -> None:
    services = FakeServices(build_volume({}), token_refusals=1)
    volumes = VolumeClient(
        base_url_override=f"https://{API_HOST}",
        http_client_override=services.http_client(),
        management_client_override=services.management_client(_ReplacingCredentials()),
    )
    volumes.fetch_manifest(REF)
    assert [
        request.headers["authorization"] for request in services.token_requests()
    ] == ["Bearer baseten-token-1", "Bearer baseten-token-2"]


def test_a_mint_refused_twice_fails() -> None:
    services = FakeServices(build_volume({}), token_refusals=3)
    volumes = VolumeClient(
        base_url_override=f"https://{API_HOST}",
        http_client_override=services.http_client(),
        management_client_override=services.management_client(_ReplacingCredentials()),
    )
    with pytest.raises(VolumeAPIError) as raised:
        volumes.fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code) == ("Baseten API", 401)
    assert len(services.token_requests()) == 2


def test_a_mint_refused_for_an_api_key_is_not_retried() -> None:
    services = FakeServices(build_volume({}), token_refusals=1)
    with pytest.raises(VolumeAPIError) as raised:
        services.client().fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code) == ("Baseten API", 401)
    assert len(services.token_requests()) == 1


@posix_only
def test_a_pull_outlives_each_baseten_access_token(tmp_path: Path) -> None:
    # Origin credentials and volume tokens are near expiry, so every object read
    # resolves and mints again, and each access token is refused after one mint.
    services = FakeServices(
        build_volume(sample_tree()),
        token_expires_in=dt.timedelta(minutes=4),
        credentials_expire_in=dt.timedelta(minutes=1),
        mints_per_access_token=1,
    )
    volumes = VolumeClient(
        base_url_override=f"https://{API_HOST}",
        http_client_override=services.http_client(),
        management_client_override=services.management_client(_ReplacingCredentials()),
        max_concurrency=1,
    )

    volumes.pull(REF, tmp_path / "out")

    assert_sample_tree(tmp_path / "out")
    assert len(services.mints_by_access_token) > 2


def test_default_client_sends_the_given_credentials() -> None:
    credentials = _CountingCredentials()
    volumes = VolumeClient(credentials=credentials)
    try:
        assert volumes.management_client.options.credentials is credentials
        assert volumes.options.api_key is None
    finally:
        volumes.close()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "one of api_key or credentials"),
        ({"api_key": "k", "credentials": _CountingCredentials()}, "mutually exclusive"),
    ],
)
def test_client_takes_exactly_one_of_api_key_and_credentials(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        VolumeClient(**kwargs)


def test_token_mint_retries_transient_errors_and_reports_rejections() -> None:
    flaky = FakeServices(build_volume({}), token_failures=[503, 502])
    flaky.client().fetch_manifest(REF)
    assert len(flaky.token_requests()) == 3

    forbidden = FakeServices(
        build_volume({}),
        token_error=(403, {"code": "FORBIDDEN", "message": "volumes are not enabled"}),
    )
    with pytest.raises(VolumeAPIError) as raised:
        forbidden.client().fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code) == ("Baseten API", 403)
    assert "volumes are not enabled" in raised.value.message
    assert forbidden.resolve_requests() == []


@posix_only
def test_credentials_near_expiry_are_refreshed_by_pinned_digest(tmp_path: Path) -> None:
    services = FakeServices(
        build_volume(sample_tree()), credentials_expire_in=dt.timedelta(minutes=1)
    )

    services.client(max_concurrency=1).pull(REF, tmp_path / "out")

    refreshes = services.resolve_requests()[1:]
    assert refreshes
    for request in refreshes:
        assert (
            request.url.params["ref"]
            == f"bdn:{NAMESPACE}/{VOLUME}@{services.volume.manifest_digest}"
        )
    assert_sample_tree(tmp_path / "out")


@posix_only
def test_expired_token_from_the_bucket_forces_a_refresh_and_retry(
    tmp_path: Path,
) -> None:
    key = full_key(_s3.digest_of(b"payload"))
    services = FakeServices(
        build_volume({"a.bin": File(b"payload")}),
        s3_failures={key: [(400, s3_error("ExpiredToken"))]},
    )

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/a.bin").read_bytes() == b"payload"
    assert len(services.resolve_requests()) == 2
    assert (
        services.s3_requests()[-1]
        .headers["authorization"]
        .startswith("AWS4-HMAC-SHA256 Credential=ASIA2/")
    )


@posix_only
def test_transient_s3_errors_are_retried(tmp_path: Path) -> None:
    key = full_key(_s3.digest_of(b"payload"))
    services = FakeServices(
        build_volume({"a.bin": File(b"payload")}),
        s3_failures={
            key: [
                (503, s3_error("SlowDown")),
                (500, ""),
                (400, s3_error("RequestTimeout")),
            ]
        },
    )

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/a.bin").read_bytes() == b"payload"
    assert sum(1 for r in services.s3_requests() if r.url.path.lstrip("/") == key) == 4


@posix_only
def test_persistent_s3_error_surfaces_as_a_storage_error(tmp_path: Path) -> None:
    key = full_key(_s3.digest_of(b"payload"))
    services = FakeServices(
        build_volume({"a.bin": File(b"payload")}),
        s3_failures={key: [(403, s3_error("AccessDenied"))]},
    )

    with pytest.raises(VolumeStorageError) as raised:
        services.client().pull(REF, tmp_path / "out")
    assert (raised.value.status_code, raised.value.code, raised.value.key) == (
        403,
        "AccessDenied",
        key,
    )
    assert not (tmp_path / "out").exists()


@posix_only
def test_short_body_fails_the_content_length_check(tmp_path: Path) -> None:
    volume = build_volume({"a.bin": File(b"correct bytes")})
    services = FakeServices(volume)
    key = full_key(_s3.digest_of(b"correct bytes"))

    def truncating(request: httpx.Request) -> httpx.Response:
        response = services.handle(request)
        if request.url.path.lstrip("/") == key:
            response.headers["content-length"] = str(len(response.content) + 5)
        return response

    volumes = VolumeClient(
        api_key=API_KEY,
        http_client_override=httpx.Client(transport=httpx.MockTransport(truncating)),
        management_client_override=services.management_client(),
    )
    with pytest.raises(VolumeIntegrityError, match="Content-Length said"):
        volumes.pull(REF, tmp_path / "out")


@posix_only
def test_nothing_is_written_when_the_manifest_escapes(tmp_path: Path) -> None:
    volume = build_volume({"ok.txt": File(b"fine")})
    volume.put_manifest(
        [
            manifest_header(2, 8),
            PROVENANCE,
            file_record("ok.txt", b"fine"),
            file_record("../evil.txt", b"fine"),
        ]
    )

    with pytest.raises(VolumePathError, match="escapes the volume root"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")
    assert list(tmp_path.iterdir()) == []


def test_transient_resolve_errors_are_retried() -> None:
    services = FakeServices(build_volume({}), resolve_failures=[503, 502])
    assert services.client().fetch_manifest(REF).version_ref == pinned(services)
    assert len(services.resolve_requests()) == 3


def test_a_volume_token_cannery_refuses_is_minted_again_once() -> None:
    services = FakeServices(build_volume({}), resolve_failures=[401])
    assert services.client().fetch_manifest(REF).version_ref == pinned(services)
    assert len(services.token_requests()) == 2
    assert len(services.resolve_requests()) == 2


def test_a_volume_token_cannery_refuses_is_not_used_again() -> None:
    services = FakeServices(build_volume({}), resolve_failures=[401, 401])
    volumes = services.client()
    with pytest.raises(VolumeAPIError) as raised:
        volumes.fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code) == ("cannery", 401)
    assert len(services.token_requests()) == 2

    volumes.fetch_manifest(REF)
    assert len(services.token_requests()) == 3


def test_cannery_errors_carry_the_reason() -> None:
    services = FakeServices(
        build_volume({}),
        resolve_error=(
            404,
            {
                "error": {
                    "code": "NOT_FOUND",
                    "message": "tag not found: step-100",
                    "reason": "NOT_FOUND",
                    "domain": "bdn.baseten.co",
                }
            },
        ),
    )
    with pytest.raises(VolumeAPIError) as raised:
        services.client().fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code, raised.value.reason) == (
        "cannery",
        404,
        "NOT_FOUND",
    )


def test_non_envelope_cannery_errors_keep_the_body() -> None:
    services = FakeServices(
        build_volume({}), resolve_error=(502, "<html>bad gateway</html>")
    )
    with pytest.raises(VolumeAPIError) as raised:
        services.client().fetch_manifest(REF)
    assert (raised.value.service, raised.value.status_code) == ("cannery", 502)
    assert "bad gateway" in raised.value.message
    assert len(services.resolve_requests()) == _s3.ATTEMPTS, (
        "502 is retried before it surfaces"
    )


def test_missing_bdn_endpoint_is_an_error_unless_overridden() -> None:
    services = FakeServices(build_volume({}), bdn_endpoint=None)
    with pytest.raises(VolumeConnectionError, match="bdn_endpoint_override"):
        services.client().fetch_manifest(REF)
    assert services.client(bdn_endpoint_override="https://bdn.test").fetch_manifest(
        REF
    ).version_ref == pinned(services)


def test_slabmap_volumes_are_unsupported(tmp_path: Path) -> None:
    volume = StoredVolume()
    volume.put_manifest(
        [
            manifest_header(1),
            {"_type": "file", "_kind": "slabmap", "mode": "0644", "path": "big.bin"},
        ]
    )
    services = FakeServices(volume)
    with pytest.raises(VolumeUnsupportedError, match="slabmap"):
        services.client().fetch_manifest(REF)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": ""},
        {"api_key": "k", "max_concurrency": 0},
        {"api_key": "k", "max_bytes_in_flight": 0},
        {"api_key": "k", "request_timeout_sec": 0},
    ],
)
def test_options_reject_nonsense_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VolumeClientOptions(**kwargs)


def test_default_client_targets_the_public_api() -> None:
    volumes = VolumeClient(api_key="k")
    try:
        assert volumes.options.base_url == "https://api.baseten.co"
        assert volumes.management_client.options.base_url == "https://api.baseten.co"
        assert volumes.close_http_client_on_close is True
        assert volumes.http_client.headers["user-agent"].startswith("baseten-bdn/")
    finally:
        volumes.close()


def test_byte_budget_admits_oversized_requests_alone() -> None:
    budget = ByteBudget(10)
    budget.acquire(8)
    budget.release(8)
    budget.acquire(50)
    budget.release(50)
    with pytest.raises(ValueError):
        ByteBudget(0)


# --- schema v2 binary chunkmap chains ---------------------------------------


def binary_tree(**options: Any) -> dict[str, File | Dir | Symlink]:
    data = bytes(range(1, 251)) * 10  # 2500 bytes, no zero chunk: 3 chunks of 1000
    return {"w.bin": File(data, chunk_size=1000, binary=True, **options)}


@posix_only
def test_pull_reads_a_single_segment_binary_chunkmap(tmp_path: Path) -> None:
    services = FakeServices(build_volume(binary_tree()))

    result = services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == bytes(range(1, 251)) * 10
    assert result.bytes_written == 2500
    assert len(services.s3_requests()) == 1 + 1 + 3  # manifest, segment, chunks


@posix_only
def test_pull_follows_a_binary_chunkmap_chain_one_get_per_segment(
    tmp_path: Path,
) -> None:
    services = FakeServices(build_volume(binary_tree(segment_entries=2)))

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == bytes(range(1, 251)) * 10
    assert len(services.s3_requests()) == 1 + 2 + 3  # manifest, 2 segments, chunks


@posix_only
def test_pull_writes_zeros_for_holes_without_fetching_them(tmp_path: Path) -> None:
    data = b"a" * 1000 + bytes(1000) + b"b" * 500
    tree: dict[str, File | Dir | Symlink] = {
        "s.bin": File(data, chunk_size=1000, binary=True, sparse=True)
    }
    services = FakeServices(build_volume(tree))

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/s.bin").read_bytes() == data
    assert len(services.s3_requests()) == 1 + 1 + 2  # the hole costs no GET


@posix_only
def test_pull_writes_zeros_for_holes_in_a_schema_v1_jsonl_chunkmap(
    tmp_path: Path,
) -> None:
    data = b"a" * 1000 + bytes(1000) + b"b" * 500
    tree: dict[str, File | Dir | Symlink] = {
        "s.bin": File(data, chunk_size=1000, sparse=True)
    }
    services = FakeServices(build_volume(tree))

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/s.bin").read_bytes() == data
    assert len(services.s3_requests()) == 1 + 1 + 2  # manifest, chunkmap, 2 chunks


@posix_only
def test_pull_follows_a_three_segment_chain(tmp_path: Path) -> None:
    services = FakeServices(build_volume(binary_tree(segment_entries=1)))

    services.client().pull(REF, tmp_path / "out")

    assert (tmp_path / "out/w.bin").read_bytes() == bytes(range(1, 251)) * 10
    assert len(services.s3_requests()) == 1 + 3 + 3  # manifest, 3 segments, chunks


@posix_only
def test_pull_refuses_a_chain_longer_than_the_segment_cap(tmp_path: Path) -> None:
    data = bytes([1]) * (10 * (_manifest.MAX_CHUNKMAP_SEGMENTS + 1))
    tree: dict[str, File | Dir | Symlink] = {
        "w.bin": File(data, chunk_size=10, binary=True, segment_entries=1)
    }
    services = FakeServices(build_volume(tree))

    with pytest.raises(VolumeProtocolError, match="more than 64 segments"):
        services.client().pull(REF, tmp_path / "out")


@posix_only
def test_pull_refuses_a_chain_that_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A BLAKE3 cycle cannot be built, so the parser is made to report one.
    services = FakeServices(build_volume(binary_tree()))
    head_digest = _client_head_digest(services)
    real = _manifest.parse_binary_segment
    monkeypatch.setattr(
        _manifest,
        "parse_binary_segment",
        lambda data: real(data).model_copy(update={"next_digest": head_digest}),
    )

    with pytest.raises(VolumeProtocolError, match="cycles back"):
        services.client().pull(REF, tmp_path / "out")


def _client_head_digest(services: FakeServices) -> str:
    manifest = services.client().fetch_manifest(REF)
    assert manifest.entries
    key = next(
        k for k, (_, ct) in services.volume.objects.items() if "chunkmap.v2" in ct
    )
    return "b3:" + key.rsplit("/", 1)[1]


def _rewrite_manifest(volume: Any, edit: Any, content_type: str | None = None) -> None:
    body = next(v[0] for v in volume.objects.values() if "manifest" in v[1])
    records = [json.loads(line) for line in _s3.zstd.decompress(body).splitlines()]
    edit(records)
    volume.put_manifest(records, content_type)


def _retype(volume: Any, kind: str, old: str, new: str) -> None:
    for key, (body, content_type) in list(volume.objects.items()):
        if kind in content_type:
            volume.objects[key] = (body, content_type.replace(old, new))


def test_fetch_manifest_reads_a_v2_manifest_with_file_sizes() -> None:
    services = FakeServices(build_volume(binary_tree(segment_entries=2)))

    manifest = services.client().fetch_manifest(REF)

    (entry,) = [e for e in manifest.entries if e.path == "/w.bin"]
    assert entry.size == 2500


def test_fetch_manifest_refuses_a_v2_header_under_a_v1_content_type() -> None:
    volume = build_volume(binary_tree())
    _retype(volume, "manifest", "manifest.v2", "manifest.v1")

    with pytest.raises(VolumeProtocolError, match="Content-Type says v1"):
        FakeServices(volume).client().fetch_manifest(REF)


def test_fetch_manifest_reports_a_newer_content_type_as_unsupported() -> None:
    volume = build_volume(binary_tree())
    _retype(volume, "manifest", "manifest.v2", "manifest.v3")

    with pytest.raises(VolumeUnsupportedError, match="upgrade"):
        FakeServices(volume).client().fetch_manifest(REF)


def test_fetch_manifest_reports_a_newer_header_schema_as_unsupported() -> None:
    volume = build_volume(binary_tree())

    def edit(records: list[dict[str, Any]]) -> None:
        records[0]["manifest_schema"] = "v3"

    _rewrite_manifest(volume, edit)

    with pytest.raises(VolumeUnsupportedError, match="newer than this SDK"):
        FakeServices(volume).client().fetch_manifest(REF)


@posix_only
def test_pull_refuses_a_chunkmap_of_the_wrong_version_for_a_binary_file(
    tmp_path: Path,
) -> None:
    volume = build_volume(binary_tree())
    _retype(volume, "chunkmap.v2", "chunkmap.v2", "chunkmap.v1")

    with pytest.raises(VolumeProtocolError, match="expected version v2"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


@posix_only
def test_pull_reports_a_newer_chunkmap_version_as_unsupported(tmp_path: Path) -> None:
    volume = build_volume(binary_tree())
    _retype(volume, "chunkmap.v2", "chunkmap.v2", "chunkmap.v3")

    with pytest.raises(VolumeUnsupportedError, match="upgrade"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


@posix_only
def test_pull_rejects_a_binary_segment_whose_digest_is_wrong(tmp_path: Path) -> None:
    volume = build_volume(binary_tree())
    key, (_, content_type) = next(
        (k, v) for k, v in volume.objects.items() if "chunkmap.v2" in v[1]
    )
    other = binary_segment(
        [(0, 1000, bytes(32))],
        chunk_size=1000,
        total=2500,
        continuation=False,
        next_digest=None,
    )
    volume.objects[key] = (_s3.zstd.compress(other), content_type)

    with pytest.raises(VolumeIntegrityError, match="does not match"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


@posix_only
def test_pull_refuses_a_head_size_that_is_not_the_head_segment_length(
    tmp_path: Path,
) -> None:
    volume = build_volume(binary_tree())

    def edit(records: list[dict[str, Any]]) -> None:
        for record in records:
            if record.get("_kind") == "chunkmap":
                record["size"] += 64

    _rewrite_manifest(volume, edit)

    with pytest.raises(VolumeProtocolError, match="file record says"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


@posix_only
def test_pull_refuses_a_sparse_file_whose_chunkmap_has_no_holes(
    tmp_path: Path,
) -> None:
    volume = build_volume(binary_tree())

    def edit(records: list[dict[str, Any]]) -> None:
        for record in records:
            if record.get("_kind") == "chunkmap":
                record["sparse"] = True

    _rewrite_manifest(volume, edit)

    with pytest.raises(VolumeProtocolError, match="no holes"):
        FakeServices(volume).client().pull(REF, tmp_path / "out")


def test_decode_object_gates_kind_and_version() -> None:
    data = b"x"
    digest = _s3.digest_of(data)

    def decode(content_type: str, versions: tuple[str, ...]) -> bytes:
        return _s3.decode_object(
            data,
            content_type,
            expected_kind="manifest",
            expected_digest=digest,
            versions=versions,
        )

    prefix = "application/vnd.baseten.bdn."
    assert decode(prefix + "manifest.v2", ("v1", "v2")) == data
    with pytest.raises(VolumeProtocolError, match="expected a manifest"):
        decode(prefix + "chunkmap.v1", ("v1",))
    with pytest.raises(VolumeProtocolError, match="expected version v1"):
        decode(prefix + "manifest.v0", ("v1",))
    with pytest.raises(VolumeUnsupportedError, match="newer than this SDK"):
        decode(prefix + "manifest.v3", ("v1", "v2"))


def seg(entries: list[tuple[int, int, bytes | None]], **kw: Any) -> bytes:
    return binary_segment(
        entries,
        chunk_size=kw.get("chunk_size", 1000),
        total=kw.get("total", 2000),
        continuation=kw.get("continuation", False),
        next_digest=kw.get("next_digest"),
    )


_D = bytes(range(32))
_NEXT = "b3:" + "ab" * 32
_GOOD = seg([(0, 1000, _D), (1000, 1000, _D)])


def _flip(data: bytes, index: int, value: int) -> bytes:
    return data[:index] + bytes([value]) + data[index + 1 :]


@pytest.mark.parametrize(
    ("segments", "match"),
    [
        pytest.param([_flip(_GOOD, 6, 8)], "undefined flag", id="undefined-flag"),
        pytest.param(
            [_GOOD[:4] + (2).to_bytes(2, "little") + _GOOD[6:]],
            "segment version 2",
            id="segment-version",
        ),
        pytest.param([_flip(_GOOD, 7, 1)], "reserved", id="reserved-byte"),
        pytest.param([_flip(_GOOD, 6, 1)], "HAS_NEXT disagrees", id="has-next-no-next"),
        pytest.param([_flip(_GOOD, 6, 4)], "HAS_HOLES disagrees", id="has-holes-none"),
        pytest.param([_GOOD + bytes(64)], "header counts", id="length-mismatch"),
        pytest.param([_GOOD + bytes(8 * 1024 * 1024)], "object limit", id="oversize"),
        pytest.param(
            [seg([(0, 1000, _D), (1000, 1000, _D)], total=2500)],
            "file record says 2000",
            id="total-mismatch",
        ),
        pytest.param(
            [seg([(0, 1000, _D), (1000, 1000, _D)], continuation=True)],
            "head segment",
            id="continuation-as-head",
        ),
        pytest.param(
            [
                seg([(0, 1000, _D)], next_digest=_NEXT),
                seg([(1000, 1000, _D)], continuation=False),
            ],
            "flagged as a head",
            id="head-as-continuation",
        ),
        pytest.param(
            [
                seg([(0, 1000, _D)], next_digest=_NEXT),
                seg([(1000, 1000, _D)], continuation=True, chunk_size=500),
            ],
            "disagree on chunk_size",
            id="chunk-size-mismatch",
        ),
        pytest.param(
            [seg([(0, 1000, _D), (1000, 1500, _D)])],
            "breaks chunk_size",
            id="entry-over-chunk-size",
        ),
        pytest.param(
            [seg([(0, 500, _D), (500, 1000, _D), (1500, 500, _D)])],
            "short chunk before the last",
            id="short-interior",
        ),
        pytest.param([seg([(0, 1000, _D)])], "sum to 1000", id="entries-short-of-file"),
        pytest.param(
            [
                seg([(0, 1000, _D), (1000, 1000, _D)], next_digest=_NEXT),
                seg([], continuation=True),
            ],
            "no entries",
            id="empty-continuation",
        ),
    ],
)
def test_binary_chain_rejects_bad_segments(segments: list[bytes], match: str) -> None:
    with pytest.raises(VolumeProtocolError, match=match):
        parsed = [_manifest.parse_binary_segment(data) for data in segments]
        _manifest.join_binary_chain(parsed, 2000, sparse=False)


def test_binary_chain_requires_sparse_to_match_holes_across_the_chain() -> None:
    dense = _manifest.parse_binary_segment(_GOOD)
    holey = _manifest.parse_binary_segment(seg([(0, 1000, _D), (1000, 1000, None)]))

    assert len(_manifest.join_binary_chain([holey], 2000, sparse=True)) == 1
    with pytest.raises(VolumeProtocolError, match="not marked sparse"):
        _manifest.join_binary_chain([holey], 2000, sparse=False)
    with pytest.raises(VolumeProtocolError, match="no holes"):
        _manifest.join_binary_chain([dense], 2000, sparse=True)


# --- listing and describing -------------------------------------------------

TOMBSTONED_DIGEST = "b3:" + "d" * 64


def paths(listing: VolumeEntryListing) -> list[str]:
    return [entry.path for entry in listing.items]


def test_list_without_a_ref_walks_every_namespace_page() -> None:
    services = FakeServices(
        build_volume({}), namespaces=["alpha", "beta", "gamma"], page_size=2
    )
    volumes = services.client()

    listing = volumes.list()

    assert isinstance(listing, NamespaceListing)
    assert [n.name for n in listing.items] == ["alpha", "beta", "gamma"]
    assert listing.items[0].ref == VolumeRef("alpha")
    first, second = services.inventory_requests()
    assert first.url.path == "/v1/volumes/namespaces"
    assert first.url.params["limit"] == "1000" and "cursor" not in first.url.params
    assert second.url.params["cursor"] == "2"
    assert volumes.list("bdn:") == listing
    assert services.token_requests() == [], "inventory needs no cannery token"
    with pytest.raises(VolumeRefError, match="takes no recursion"):
        volumes.list(recursive=True)


def test_list_namespace_ref_walks_every_volume_page() -> None:
    digest = "b3:" + "a" * 64
    services = FakeServices(
        build_volume({}),
        volumes=[
            api_volume("first", digest),
            api_volume("second", None),
            api_volume("third", digest),
        ],
        page_size=2,
    )

    listing = services.client().list(f"bdn:{NAMESPACE}")

    assert isinstance(listing, VolumeListing)
    assert listing.namespace == NAMESPACE
    assert [v.name for v in listing.items] == ["first", "second", "third"]
    first = listing.items[0]
    assert first.kind == "volume" and first.ref == VolumeRef(NAMESPACE, "first")
    assert first.head is not None
    assert first.head.version_ref == VolumeRef(NAMESPACE, "first", digest=digest)
    assert first.head.total_size == 1234
    assert [(t.name, t.digest) for t in first.tags] == [("step-100", digest)]
    assert (first.tag_count, first.versions_alive, first.versions_tombstoned) == (
        2,
        3,
        1,
    )
    assert listing.items[1].head is None
    assert [r.url.params.get("cursor") for r in services.inventory_requests()] == [
        None,
        "2",
    ]
    assert {r.method for r in services.inventory_requests()} == {"GET"}
    with pytest.raises(VolumeRefError, match="takes no recursion"):
        services.client().list(f"bdn:{NAMESPACE}", recursive=True)


def test_list_entries_lists_immediate_children_of_one_pinned_version() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()

    root = volumes.list(REF)
    adapter = volumes.list(f"{REF}/adapter")

    assert isinstance(root, VolumeEntryListing) and isinstance(
        adapter, VolumeEntryListing
    )
    assert paths(root) == ["/adapter"]
    assert paths(adapter) == [
        "/adapter/abs",
        "/adapter/config.json",
        "/adapter/empty.marker",
        "/adapter/hardlink-a",
        "/adapter/hardlink-b",
        "/adapter/latest",
        "/adapter/sub",
        "/adapter/weights.bin",
    ]
    assert adapter.version_ref == pinned(services), "tag resolved to its digest"
    by_path = {e.path: e for e in adapter.items}
    assert by_path["/adapter/sub"].kind is VolumeEntryKind.DIRECTORY
    assert by_path["/adapter/sub"].mode == 0o555
    assert by_path["/adapter/weights.bin"].size == 16384
    assert by_path["/adapter/latest"].link_target == "weights.bin"
    assert [r.url.params["ref"] for r in services.resolve_requests()] == [REF, REF], (
        "each listing resolves once, without its path"
    )
    assert len(services.s3_requests()) == 2, "only manifests are read"

    head = volumes.list(VOLUME_REF)
    assert isinstance(head, VolumeEntryListing) and paths(head) == ["/adapter"]
    assert services.resolve_requests()[-1].url.params["ref"] == VOLUME_REF


def test_list_entries_recursively_lists_every_descendant() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()

    under = volumes.list(f"{REF}/adapter", recursive=True)
    everything = volumes.list(REF, recursive=True)

    assert isinstance(under, VolumeEntryListing)
    assert isinstance(everything, VolumeEntryListing)
    assert "/adapter" not in paths(under), "the listed directory is not its own entry"
    assert "/adapter/sub/note.txt" in paths(under)
    assert len(under.items) == 9
    assert paths(everything) == ["/adapter", *paths(under)]


def test_list_synthesizes_directories_no_record_describes() -> None:
    services = FakeServices(
        build_volume(
            {
                "a/b/c.txt": File(b"c"),
                "a/d.txt": File(b"d"),
                "e/f.txt": File(b"f"),
                "e/g": Dir(mode="0700"),
                "e/g/h.txt": File(b"h"),
            }
        )
    )
    volumes = services.client()

    root = volumes.list(REF)
    a = volumes.list(f"{REF}/a")
    e = volumes.list(f"{REF}/e")
    flat = volumes.list(REF, recursive=True)

    assert isinstance(root, VolumeEntryListing)
    assert root.items == [
        VolumeEntry(path="/a", kind=VolumeEntryKind.DIRECTORY),
        VolumeEntry(path="/e", kind=VolumeEntryKind.DIRECTORY),
    ]
    assert isinstance(a, VolumeEntryListing) and paths(a) == ["/a/b", "/a/d.txt"]
    assert a.items[0].mode is None, "implied, so nothing is recorded"
    assert isinstance(e, VolumeEntryListing)
    assert [(x.path, x.mode) for x in e.items] == [
        ("/e/f.txt", 0o644),
        ("/e/g", 0o700),
    ], "a record replaces the synthesized directory, whatever order it came in"
    assert isinstance(flat, VolumeEntryListing)
    assert paths(flat) == ["/a/b/c.txt", "/a/d.txt", "/e/f.txt", "/e/g", "/e/g/h.txt"]


@pytest.mark.parametrize(
    ("path", "match"),
    [
        ("adapter/config.json", "is a file, which has no entries"),
        ("adapter/latest", "is a symlink, which has no entries"),
        ("adapter/missing", "has no entry at /adapter/missing"),
    ],
)
def test_list_entries_rejects_paths_that_are_not_directories(
    path: str, match: str
) -> None:
    with pytest.raises(VolumePathError, match=match):
        FakeServices(build_volume(sample_tree())).client().list(f"{REF}/{path}")


def test_describe_a_volume() -> None:
    services = FakeServices(build_volume(sample_tree()))

    volume = services.client().describe(VOLUME_REF)

    assert isinstance(volume, Volume) and volume.kind == "volume"
    assert volume.ref == VolumeRef(NAMESPACE, VOLUME) and volume.name == VOLUME
    assert volume.head is not None and volume.head.version_ref == pinned(services)
    assert volume.head.created_at == dt.datetime(2026, 9, 15, 12, 34, 56, tzinfo=dt.UTC)
    (request,) = services.inventory_requests()
    assert (request.method, request.url.path) == (
        "GET",
        f"/v1/volumes/{NAMESPACE}/{VOLUME}",
    )
    assert services.resolve_requests() == [], "described through the Baseten API alone"


@pytest.mark.parametrize(
    ("selector", "encoded"),
    [(":step-100", "%3Astep-100"), ("@{digest}", "%40b3%3A{hex}")],
)
def test_describe_a_version_pins_it(selector: str, encoded: str) -> None:
    services = FakeServices(build_volume(sample_tree()))
    digest = services.volume.manifest_digest
    hex_digest = digest.removeprefix("b3:")

    version = services.client().describe(VOLUME_REF + selector.format(digest=digest))

    assert isinstance(version, VolumeVersionDetail) and version.kind == "version"
    assert version.version_ref == pinned(services)
    assert (version.digest, version.entry_count, version.total_size) == (
        digest,
        10,
        1234,
    )
    assert version.is_head and version.tags == ["step-100"]
    assert (version.lifecycle, version.tombstoned_at) == ("ALIVE", None)
    (request,) = services.inventory_requests()
    assert request.url.raw_path.decode().endswith(
        "/versions/" + encoded.format(hex=hex_digest)
    )


def test_describe_an_unknown_tag_is_an_api_error() -> None:
    with pytest.raises(VolumeAPIError) as caught:
        FakeServices(build_volume({})).client().describe(f"{VOLUME_REF}:missing")
    assert (caught.value.service, caught.value.status_code) == ("Baseten API", 404)


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        (f"bdn:{NAMESPACE}", "names a namespace, which has nothing to describe"),
        (f"{REF}/adapter", r"list\(\) or fetch_manifest\(\)"),
        (f"{VOLUME_REF}/adapter", r"list\(\) or fetch_manifest\(\)"),
    ],
)
def test_describe_refuses_namespaces_and_paths(ref: str, match: str) -> None:
    services = FakeServices(build_volume({}))
    with pytest.raises(VolumeRefError, match=match):
        services.client().describe(ref)
    assert services.requests == []


def test_list_versions_leaves_out_tombstoned_versions_unless_asked() -> None:
    services = FakeServices(build_volume({}))
    alive = services.volume.manifest_digest
    services.versions = [
        api_version(alive),
        api_version(
            TOMBSTONED_DIGEST,
            lifecycle="TOMBSTONED",
            is_head=False,
            tags=[],
            sequence=None,
            total_size_bytes=None,
            tombstoned_at="2026-09-16T00:00:00Z",
            delete_after="2026-10-16T00:00:00Z",
        ),
    ]
    volumes = services.client()

    live = volumes.list_versions(VOLUME_REF)
    every = volumes.list_versions(VOLUME_REF, include_tombstoned=True)

    assert live.volume_ref == VolumeRef(NAMESPACE, VOLUME)
    assert [v.digest for v in live.items] == [alive]
    assert [v.lifecycle for v in every.items] == ["ALIVE", "TOMBSTONED"]
    gone = every.items[1]
    assert gone.version_ref == VolumeRef(NAMESPACE, VOLUME, digest=TOMBSTONED_DIGEST)
    assert (gone.sequence, gone.total_size) == (None, None)
    assert gone.delete_after == dt.datetime(2026, 10, 16, tzinfo=dt.UTC)
    assert [
        r.url.params["include_tombstoned"] for r in services.inventory_requests()
    ] == ["false", "true"]
    assert {r.method for r in services.inventory_requests()} == {"GET"}


@pytest.mark.parametrize("ref", [f"bdn:{NAMESPACE}", REF, f"{VOLUME_REF}/adapter"])
def test_list_versions_needs_exactly_a_volume(ref: str) -> None:
    services = FakeServices(build_volume({}))
    with pytest.raises(VolumeRefError, match="version history belongs to a volume"):
        services.client().list_versions(ref)
    assert services.requests == []


def test_inventory_retries_transient_api_errors_and_reports_rejections() -> None:
    services = FakeServices(build_volume({}), api_error=(503, {"error": "busy"}))
    with pytest.raises(VolumeAPIError) as caught:
        services.client().list()
    assert caught.value.status_code == 503
    assert len(services.inventory_requests()) == _s3.ATTEMPTS

    services = FakeServices(build_volume({}), api_error=(403, {"error": "denied"}))
    with pytest.raises(VolumeAPIError) as caught:
        services.client().describe(VOLUME_REF)
    assert (caught.value.service, caught.value.status_code) == ("Baseten API", 403)
    assert len(services.inventory_requests()) == 1, "a rejection is not retried"


def test_off_contract_inventory_is_a_protocol_error() -> None:
    services = FakeServices(build_volume({}), volumes=[{"name": "no-other-fields"}])
    with pytest.raises(VolumeProtocolError, match="off contract"):
        services.client().list(f"bdn:{NAMESPACE}")

    services = FakeServices(build_volume({}))
    services.versions = [api_version("b3:short")]
    with pytest.raises(VolumeProtocolError, match="unusable digest"):
        services.client().list_versions(VOLUME_REF)


# --- single-file reads ------------------------------------------------------

WEIGHTS = bytes(range(256)) * 64


def chunk_requests(services: FakeServices) -> int:
    """Object reads other than the manifest and chunkmaps."""
    return sum(
        1
        for request in services.s3_requests()
        if services.volume.objects[request.url.path.lstrip("/")][1].startswith(CHUNK)
    )


def streaming(source: VolumeFileReader) -> _StreamingReader:
    assert isinstance(source, _StreamingReader)
    return source


def test_volume_file_reader_is_abstract() -> None:
    services = FakeServices(build_volume(sample_tree()))
    with pytest.raises(TypeError, match="abstract"):
        VolumeFileReader()  # type: ignore[abstract]
    with services.client().open(f"{REF}/adapter/weights.bin") as source:
        assert isinstance(source, VolumeFileReader)
        assert source.entry.path == "/adapter/weights.bin"


@posix_only
def test_one_client_pool_serves_every_pull_and_open_file(tmp_path: Path) -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()
    assert volumes._executor is None, "no pool until the first read needs one"

    volumes.pull(REF, tmp_path / "a")
    pool = volumes._executor
    assert pool is not None
    assert read_file(volumes, f"{REF}/adapter/weights.bin") == WEIGHTS
    volumes.pull(REF, tmp_path / "b")

    assert volumes._executor is pool, "pulls and open files share the client's pool"
    volumes.close()
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(print)
    with pytest.raises(RuntimeError, match="closed"):
        volumes.open(f"{REF}/adapter/weights.bin")


def test_a_client_that_never_reads_makes_no_pool() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()
    volumes.close()
    assert volumes._executor is None


def record_read_threads(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Names of the threads that read chunks from here on."""
    threads: set[str] = set()
    original = _client.Version.read_chunk

    def read_chunk(self: Any, chunk: Any) -> bytes:
        threads.add(current_thread().name)
        return original(self, chunk)

    monkeypatch.setattr(_client.Version, "read_chunk", read_chunk)
    return threads


@posix_only
def test_a_caller_pool_does_the_reads_and_outlives_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    threads = record_read_threads(monkeypatch)

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="caller") as pool:
        volumes = services.client(executor_override=pool)
        volumes.pull(REF, tmp_path / "out")
        assert read_file(volumes, f"{REF}/adapter/weights.bin") == WEIGHTS
        volumes.close()
        assert pool.submit(lambda: 1).result() == 1, "the client leaves it running"

    assert threads and all(name.startswith("caller") for name in threads)


@posix_only
def test_max_concurrency_one_reads_inline_with_no_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client(max_concurrency=1)
    threads = record_read_threads(monkeypatch)

    assert volumes._executor is None
    volumes.pull(REF, tmp_path / "out")
    assert (tmp_path / "out/adapter/weights.bin").read_bytes() == WEIGHTS
    with volumes.open(f"{REF}/adapter/weights.bin") as source:
        assert not streaming(source)._requested, "nothing is fetched ahead"
        assert source.read() == WEIGHTS
    assert threads == {current_thread().name}


@posix_only
def test_a_failed_pull_settles_its_tasks_before_it_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    volume = build_volume(sample_tree())
    fourth = WEIGHTS[9000:12000]
    volume.objects[full_key(_s3.digest_of(fourth))] = (b"x" * 3000, CHUNK)
    services = FakeServices(volume)
    running = 0
    lock = Lock()
    original = _client._Materializer._fetch_chunk

    def fetch_chunk(self: Any, path: Path, chunk: Any) -> int:
        nonlocal running
        with lock:
            running += 1
        try:
            if chunk.offset > 9000:
                # Still writing when the corrupt fourth chunk fails the pull.
                time.sleep(0.2)
            return original(self, path, chunk)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(_client._Materializer, "_fetch_chunk", fetch_chunk)

    with pytest.raises(VolumeIntegrityError):
        services.client(max_concurrency=4).pull(REF, tmp_path / "out")
    assert running == 0, "no chunk write outlives the pull"
    assert not (tmp_path / "out").exists()


def test_open_reads_one_verified_file_from_one_pinned_version() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client()

    assert read_file(volumes, f"{REF}/adapter/config.json") == b'{"r": 16}\n'
    assert read_file(volumes, f"{REF}/adapter/weights.bin") == WEIGHTS
    assert read_file(volumes, f"{REF}/adapter/hardlink-b") == b"shared inode\n"
    assert len(services.resolve_requests()) == 3, "each open resolves once"

    with volumes.open(f"{REF}/adapter/config.json") as source:
        assert source.version_ref == pinned(services)
        assert source.entry.path == "/adapter/config.json"
        assert source.entry.size == 10 and source.entry.mode == 0o644
        assert source.readable() and not source.seekable()


def read_file(volumes: VolumeClient, ref: str) -> bytes:
    with volumes.open(ref) as source:
        return source.read()


def test_open_streams_a_multi_chunk_file_in_order() -> None:
    services = FakeServices(build_volume(sample_tree()))

    with services.client().open(f"{REF}/adapter/weights.bin") as source:
        pieces = []
        while piece := source.read(1000):
            pieces.append(piece)
        assert source.tell() == len(WEIGHTS)
        assert source.read() == b"" and source.read1() == b""

    assert b"".join(pieces) == WEIGHTS
    assert [len(p) for p in pieces[:4]] == [1000, 1000, 1000, 1000], (
        "a read spans chunk boundaries rather than stopping at them"
    )
    assert chunk_requests(services) == 6


def test_open_supports_readinto_read1_and_readline_across_chunks() -> None:
    text = b"".join(f"line {n}\n".encode() for n in range(20))
    services = FakeServices(build_volume({"log.txt": File(text, chunk_size=5)}))
    volumes = services.client()

    with volumes.open(f"{REF}/log.txt") as source:
        assert list(source) == text.splitlines(keepends=True)
    with volumes.open(f"{REF}/log.txt") as source:
        buffer = bytearray(12)
        assert source.readinto(buffer) == 12 and bytes(buffer) == text[:12]
        assert source.read1(100) == text[12:15], "read1 stops at the chunk's end"
        assert source.readline() == b"ine 2\n"


def test_peek_returns_at_most_a_buffer_so_readline_stays_linear() -> None:
    # One chunk of three buffers, since DEFAULT_BUFFER_SIZE varies across Python versions.
    lines = [f"{n:07}\n".encode() for n in range(3 * io.DEFAULT_BUFFER_SIZE // 8)]
    text = b"".join(lines)
    services = FakeServices(build_volume({"log.txt": File(text, chunk_size=len(text))}))

    with services.client().open(f"{REF}/log.txt") as source:
        assert isinstance(source, _StreamingReader)
        assert source.peek() == text[: io.DEFAULT_BUFFER_SIZE]
        assert (
            source.peek(io.DEFAULT_BUFFER_SIZE * 2)
            == text[: io.DEFAULT_BUFFER_SIZE * 2]
        )
        assert source.tell() == 0, "peek consumes nothing"
        assert list(source) == lines


def test_open_bounds_the_chunks_it_fetches_ahead() -> None:
    services = FakeServices(build_volume(sample_tree()))

    with services.client(max_bytes_in_flight=6000).open(
        f"{REF}/adapter/weights.bin"
    ) as source:
        assert len(streaming(source)._requested) == 1, (
            "two copies of a 3000-byte chunk fill it"
        )
        assert source.read() == WEIGHTS

    with services.client(max_bytes_in_flight=1).open(
        f"{REF}/adapter/weights.bin"
    ) as source:
        assert len(streaming(source)._requested) == 1, (
            "a chunk over the bound is fetched alone"
        )
        assert source.read() == WEIGHTS


def test_closing_a_stream_early_stops_fetching_and_keeps_the_client() -> None:
    services = FakeServices(build_volume(sample_tree()))
    volumes = services.client(max_bytes_in_flight=6000)

    source = volumes.open(f"{REF}/adapter/weights.bin")
    assert source.read(3000) == WEIGHTS[:3000]
    source.close()

    assert chunk_requests(services) <= 3, "chunks past the window are never read"
    with pytest.raises(ValueError, match="closed"):
        source.read()
    assert read_file(volumes, f"{REF}/adapter/config.json") == b'{"r": 16}\n'


def test_a_corrupt_chunk_raises_before_any_of_its_bytes_are_returned() -> None:
    volume = build_volume(sample_tree())
    fourth = WEIGHTS[9000:12000]
    volume.objects[full_key(_s3.digest_of(fourth))] = (b"x" * 3000, CHUNK)
    services = FakeServices(volume)

    source = services.client().open(f"{REF}/adapter/weights.bin")
    assert source.read(9000) == WEIGHTS[:9000]
    with pytest.raises(VolumeIntegrityError, match="does not match"):
        source.read(1)
    assert source.closed, "a failed stream closes itself"

    with pytest.raises(VolumeIntegrityError):
        read_file(services.client(), f"{REF}/adapter/weights.bin")


@pytest.mark.parametrize("binary", [False, True], ids=["jsonl", "binary"])
@pytest.mark.parametrize(
    "data",
    [
        b"a" * 1000 + bytes(1000) + b"b" * 500,
        bytes(1000) + b"a" * 1000,
        b"a" * 1000 + bytes(1500),
    ],
    ids=["inner-hole", "leading-hole", "trailing-hole"],
)
def test_open_reads_holes_as_zeros_without_fetching_them(
    data: bytes, binary: bool
) -> None:
    tree: dict[str, File | Dir | Symlink] = {
        "s.bin": File(data, chunk_size=1000, binary=binary, sparse=True)
    }
    services = FakeServices(build_volume(tree))
    volumes = services.client()

    assert read_file(volumes, f"{REF}/s.bin") == data
    assert chunk_requests(services) == sum(
        1 for start in range(0, len(data), 1000) if any(data[start : start + 1000])
    )
    with volumes.open(f"{REF}/s.bin") as source:
        pieces = []
        while piece := source.read(300):
            pieces.append(piece)
        assert b"".join(pieces) == data and source.tell() == len(data)


def test_empty_files_read_without_an_object_read() -> None:
    services = FakeServices(build_volume(sample_tree()))
    assert read_file(services.client(), f"{REF}/adapter/empty.marker") == b""
    assert chunk_requests(services) == 0


def test_open_follows_symlinks_inside_the_version() -> None:
    services = FakeServices(
        build_volume(
            {
                **sample_tree(),
                "alias": Symlink("adapter/sub"),
                "chain": Symlink("adapter/latest"),
            }
        )
    )
    volumes = services.client()

    assert read_file(volumes, f"{REF}/adapter/latest") == WEIGHTS
    assert read_file(volumes, f"{REF}/adapter/abs") == b'{"r": 16}\n'
    assert read_file(volumes, f"{REF}/alias/note.txt") == b"read-only dir child\n"
    with volumes.open(f"{REF}/chain") as source:
        assert source.entry.path == "/adapter/weights.bin"
        assert source.read() == WEIGHTS


@pytest.mark.parametrize(
    ("tree", "path", "error", "match"),
    [
        (None, "adapter", VolumePathError, "is a directory"),
        (None, "adapter/sub/", VolumePathError, "is a directory"),
        (None, "adapter/missing", VolumePathError, "no file at /adapter/missing"),
        (
            {"a/b.txt": File(b"b")},
            "a",
            VolumePathError,
            "/a is a directory",
        ),
        (
            {"d": Dir(), "to-dir": Symlink("d")},
            "to-dir",
            VolumePathError,
            r"/to-dir \(resolved to /d\) is a directory",
        ),
        (
            {"dangling": Symlink("nowhere")},
            "dangling",
            VolumePathError,
            r"no file at /dangling \(resolved to /nowhere\)",
        ),
        (
            {"up": Symlink("../../etc/passwd")},
            "up",
            VolumePathError,
            "escapes the volume root",
        ),
    ],
)
def test_open_refuses_what_is_not_one_file(
    tree: dict[str, File | Dir | Symlink] | None,
    path: str,
    error: type[Exception],
    match: str,
) -> None:
    services = FakeServices(build_volume(tree or sample_tree()))
    with pytest.raises(error, match=match):
        services.client().open(f"{REF}/{path}")
    assert chunk_requests(services) == 0


@pytest.mark.parametrize("ref", [REF, f"{REF}/", VOLUME_REF, f"bdn:{NAMESPACE}"])
def test_open_needs_a_path_to_a_file(ref: str) -> None:
    services = FakeServices(build_volume(sample_tree()))
    with pytest.raises(VolumeRefError, match="names no file|names a namespace"):
        read_file(services.client(), ref)
    assert services.requests == []


def test_a_repeated_pagination_cursor_is_a_protocol_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = FakeServices(build_volume({}), namespaces=["alpha", "beta"])
    monkeypatch.setattr(
        services,
        "_page",
        lambda request, items: httpx.Response(
            200,
            json={"items": items[:1], "pagination": {"has_more": True, "cursor": "1"}},
        ),
    )
    with pytest.raises(VolumeProtocolError, match="repeated pagination cursor"):
        services.client().list()
    assert len(services.inventory_requests()) == 2


def test_open_reads_ahead_no_more_than_max_concurrency_chunks() -> None:
    services = FakeServices(build_volume(sample_tree()))
    with services.client(max_concurrency=2).open(
        f"{REF}/adapter/weights.bin"
    ) as source:
        assert len(streaming(source)._requested) == 2
        assert source.read() == WEIGHTS
