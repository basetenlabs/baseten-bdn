# baseten-bdn

Python SDK for working with BDN inside and outside Baseten.

:warning: SDK may change in incompatible ways between releases until the SDK
reaches 1.0.

This package is under initial development. It installs as `baseten-bdn` and
imports as `baseten.bdn`. The `baseten` package is a namespace shared with
other Baseten SDKs such as `baseten` and `baseten-loops`.

## Installation

```
pip install baseten-bdn
```

## Volumes

From any machine with a Baseten API key, `baseten.bdn.volumes` lists and
describes volumes, reads a version's manifest, and pulls a version into a local
directory. Everything it does is read-only. To read content, the client mints a
short-lived token through the Baseten API, resolves the ref, and reads the
volume's objects directly from storage with the credentials it is given,
verifying every object against its recorded digest.

```python
from baseten.bdn.volumes import VolumeClient

with VolumeClient(api_key="...") as volumes:
    result = volumes.pull("bdn:loops/sampler-abc123:step-100", "./checkpoint")

print(result.version_ref, result.file_count, result.bytes_written)
```

Refs are `bdn:<namespace>/<volume>` with an optional `:<tag>` or `@<digest>`
selector and an optional `/path` inside the version; `VolumeRef` parses and
renders them. A path on the ref, or `include=[...]`, narrows a pull to those
entries without moving them. A pull is staged next to `dest_dir` and renamed
into place once complete, so a failed pull leaves nothing behind; pass
`overwrite=True` to write into an existing directory in place. Pulling is
supported on Linux and macOS.

### Listing and describing

`list()` returns what a ref names, depending on how much of a ref it is: no ref
lists namespaces, a namespace lists its volumes, and a volume, version, or path
lists entries. Entry listings hold a directory's immediate children, or with
`recursive=True` everything beneath it, and carry the `version_ref` the head or
tag resolved to.

```python
with VolumeClient(api_key="...") as volumes:
    for namespace in volumes.list().items:
        print(namespace.name)

    for volume in volumes.list("bdn:loops").items:
        print(volume.ref, volume.head and volume.head.digest)

    listing = volumes.list("bdn:loops/sampler-abc123:step-100/adapter")
    print(listing.version_ref)  # bdn:loops/sampler-abc123@b3:…
    for entry in listing.items:
        print(entry.kind, entry.path, entry.size)
```

`describe()` returns a `Volume` for a volume ref and a `VolumeVersionDetail`
for a tag or digest ref; narrow on `kind`. Entry metadata comes from `list()`
or `fetch_manifest()`, so `describe()` refuses a path. `list_versions()` reads a
volume's history, newest first, and `include_tombstoned=True` adds deleted
versions that are still restorable.

```python
with VolumeClient(api_key="...") as volumes:
    version = volumes.describe("bdn:loops/sampler-abc123:step-100")
    print(version.kind, version.version_ref, version.total_size)

    for v in volumes.list_versions("bdn:loops/sampler-abc123").items:
        print(v.digest, v.lifecycle, v.tags)
```

## Hot Load

Inside a model pod that is opted in to BDN Hot Load, `baseten.bdn.hotload`
attaches BDN volumes below `/bdn/mounts` at runtime. An attach returns once the
directory is readable.

```python
from baseten.bdn.hotload import HotLoadClient

with HotLoadClient() as hotload:
    adapter = hotload.attach("bdn:adapters/sql-lora@b3:2547…", target="sql-lora")

load_adapter(adapter.path)  # /bdn/mounts/sql-lora
```

To serve another version of the same volume at the same path, attach again on
the same target. The attachment keeps its id and path, the directory is never
empty in between, and files already open keep reading the version they were
opened on.

```python
    adapter = hotload.attach("bdn:adapters/sql-lora:v2", target="sql-lora")
```

A tag is resolved again on every attach, so repeating the same ref follows a
tag that has moved. `pinned_source` on the result says which version is being
served. Attaching another volume, or other filters, on a held target is
refused with `TARGET_IN_USE`.

`AsyncHotLoadClient` offers the same methods as coroutines. Attachments belong
to the pod and stay mounted after the client is closed; call `detach` to free a
target name for another volume.

### Writable mounts

With `mode="writable"`, an attach seeds a writable mount from the source, and
`commit` publishes what the pod wrote there as a new version of the volume. The
pod needs the `write` grant on the namespace as well as `read` on the source.

```python
with HotLoadClient() as hotload:
    ckpt = hotload.attach(
        "bdn:checkpoints/run-42",  # the volume's head
        target="ckpt",
        mode="writable",
        tag="epoch-5",
        if_missing="empty",
    )
    save_checkpoint(ckpt.path)  # ordinary file writes under /bdn/mounts/ckpt
    version = hotload.commit(
        ckpt.id,
        tags=["epoch-5"],
        update_head=True,
        expect={"epoch-5": None},
    )
    hotload.detach(ckpt.id)
```

`commit` returns once the version is published, with its `digest`, `sequence`
and `tags`. The mount keeps serving reads and writes during a commit, and a
later commit publishes what was written since. A commit the mount refuses
raises `HotLoadCommitError`.

If the call runs out of time or its request is cut off, `commit` raises
`HotLoadCommitTimeoutError`, and the commit may still be running on the node.
Call `commit` again with the same arguments and the error's `idempotency_key`.
The daemon answers that key with the commit that ran or is running, and starts
it only if it never saw it. A call without the key would start another commit.
Resume before the next commit on the same attachment: the mount reports only
its latest commit, so a later one hides the version of the one before.

```python
try:
    version = hotload.commit(ckpt.id, tags=["epoch-5"], timeout_sec=300)
except HotLoadCommitTimeoutError as error:
    version = hotload.commit(
        ckpt.id, tags=["epoch-5"], idempotency_key=error.idempotency_key
    )
```

`expect` guards the refs a commit moves. The mount guards the ref its source
names (head in the example). Every other tag the commit sets, and head when
the source names a tag, needs an entry: the `b3:` digest it is expected at, or
`None` when it must not exist yet. A ref that moved in the meantime fails the
commit with `REF_MOVED`, which `HotLoadCommitError.code` reports. A daemon
that gives the reason as text alone leaves `code` as `None`, and the name is
then inside the message.

`if_missing="empty"` mounts an empty tree when the source tag or head does not
exist yet. The pod that does this holds an upload claim on the tag, so a
second pod attaching the same missing tag gets `CLAIM_HELD`. The client waits
the time the daemon asks for before it retries, for as long as the wait fits
in the request timeout, which bounds the whole attach. A startup cache can
therefore make the same call on every boot.

`detach` discards writes that were not committed. If the pod goes away first,
`on_abort="recover"` (the default) commits them as a recovery version under
`<tag>-recovery-<uid8>`, and `on_abort="discard"` drops them. `durability="commit"`
makes `fsync` on the mount return at once, so that only a commit is durable.
`get_attachment(id).write` reports the mount's write and upload progress.

Read and writable attachments differ in these ways:

- A read attach takes `include` and `exclude`. A writable attach takes neither,
  since a commit publishes the whole tree.
- A read attachment's `pinned_source` is always set. A writable attachment
  seeded empty has none.
- Read attachments of one version share a mount on the node. Each writable
  attachment has a mount of its own.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run poe lint
uv run poe typecheck
uv run poe test
```

Run `uv run poe format` to apply formatting and lint fixes.

`tests/test_volumes_e2e.py` reads a real volume and is skipped unless
`BASETEN_API_KEY` and `BASETEN_BDN_E2E_REF` are set. The ref must name a
version by tag or digest and hold at least one directory. Set
`BASETEN_BASE_URL` to test against an environment other than the public API.

## License

MIT. See [LICENSE](LICENSE).
