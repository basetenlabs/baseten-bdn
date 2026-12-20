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

Without an API key, pass `credentials`, such as baseten-python's
`WorkloadIdentityCredentials`. It is asked for a token on every mint, so a pull
can outlast one short-lived token.

```python
from baseten.client import WorkloadIdentityCredentials

credentials = WorkloadIdentityCredentials(
    trust_rule_id="...", identity_token_file="/var/run/secrets/tokens/baseten"
)
with VolumeClient(credentials=credentials) as volumes:
    volumes.pull("bdn:loops/sampler-abc123:step-100", "./checkpoint")
```

Refs are `bdn:<namespace>/<volume>` with an optional `:<tag>` or `@<digest>`
selector and an optional `/path` inside the version; `VolumeRef` parses and
renders them. A pull is staged next to `dest_dir` and renamed into place once
complete, so a failed pull leaves nothing behind; pass `overwrite=True` to
write into an existing directory in place, which leaves files the volume does
not describe alone. Pulling is supported on Linux and macOS.

### Choosing what a pull writes, and where

A path on the ref, or `include=[...]`, narrows a pull to those entries without
moving them. `strip_prefix=True` drops the ref's path from where entries land
instead, so a directory's contents land directly in `dest_dir` and a file
lands by its basename. It never changes what is selected: an `include` must
stay within the ref's path, and a symlink that resolves above it is refused,
both before anything is written.

Given a version holding `tokenizer/tokenizer.json` and
`weights/model.safetensors`:

```python
ref = "bdn:team/model:production"

volumes.pull(ref, "./out")  # out/tokenizer/…, out/weights/…
volumes.pull(f"{ref}/tokenizer", "./out")  # out/tokenizer/tokenizer.json
volumes.pull(ref, "./out", include=["tokenizer"])  # out/tokenizer/tokenizer.json
volumes.pull(f"{ref}/tokenizer", "./out", strip_prefix=True)  # out/tokenizer.json
volumes.pull(
    f"{ref}/tokenizer/tokenizer.json", "./out", strip_prefix=True
)  # out/tokenizer.json
volumes.pull(ref, "./existing", overwrite=True)  # in place, others left alone
```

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

To follow tag changes automatically, attach once with `update_policy="watch"`:

```python
with HotLoadClient() as hotload:
    adapter = hotload.attach(
        "bdn:adapters/sql-lora:live", target="sql-lora", update_policy="watch"
    )
```

New file opens at `adapter.path` see published updates; files already open keep
reading their original version. This requires a daemon with tag-watch support
and a read-only tag or head source. Writable attachments and digest-pinned
sources cannot watch. The returned attachment is a snapshot; use
`get_attachment(adapter.id)` to read its current `pinned_source` and
`update_policy`.

When watching is requested but the daemon omits the policy or reports
`"pinned"`, `attach` emits a `UserWarning` and returns the ready attachment
normally. A missing policy is unknown, rather than confirmation of pinning or
watching; an explicit `"pinned"` means the attachment is not watching.
The client does not retry or detach automatically. The returned attachment's
`update_policy` exposes what the daemon reported, and its id and path remain
available for reads, inspection, or an explicit detach.

Calls that omit the policy or explicitly request `"pinned"` still accept older
responses without a policy field. Get and list operations expose the policy
when available and return `None` when it is absent.

To stop watching, attach again with the same source and target and
`update_policy="pinned"`. The request waits for any pending swap and returns the
final pin. If it fails with retryable `SWAP_IN_FLIGHT`, watching remains enabled;
retry the disable request. Leaving `update_policy` unset omits it from the
request and preserves the default pinned behavior.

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

### Shared cache volumes

When many replicas share one writable cache volume (such as compiled artifacts
or tuned kernel configs), `SharedVolume` wraps the multi-writer lifecycle on
top of `HotLoadClient`:

```python
from pathlib import Path
from baseten.bdn.hotload import HotLoadClient, SharedVolume

with HotLoadClient() as hotload:
    volume = SharedVolume.open(
        hotload,
        "bdn:cache/kernels:v1",
        target="kernels",
        tag="v1",
        timeout_sec=30.0,
    )
    if volume is not None:
        with volume:
            load_cached_configs(volume.path)
            if volume.writable:
                new_configs = tune_missing_kernels(volume.path)

                def apply(mount: Path) -> bool:
                    return write_missing_configs(mount, new_configs)

                volume.commit(apply, timeout_sec=60.0)
```

`SharedVolume.open` falls back to a read-only attach (setting
`fallback_reason`) when write access is refused or another writer holds
`CLAIM_HELD`, and adopts a matching ready attachment after an attach timeout.
On `TARGET_IN_USE`, it never detaches another source or mode: a writable open
reuses and takes ownership of this pod's existing writable attachment of the
same source (so a restarted process can commit and detach it), whereas a found
unfiltered read-only attachment (reused or re-pinned) and any attachment reused
by a read-only open or fallback are not owned. A read attach that the daemon
answers by moving an existing read attachment of the same volume in place
(`202`, same `id`) is treated as owned and detached on `close`. Use one
`SharedVolume` per target at a time. By default (`fail_open=True`), Hot Load
errors log a warning and return `None` so startup is not blocked; pass
`fail_open=False` to raise instead. On `REF_MOVED` (when `expect` is not set),
`commit` detaches the stale mount, attaches a fresh writable mount of the
source, calls `apply_changes` again on the new mount path, and commits once
more before giving up. `close` performs a best-effort detach with a short
default timeout, retrying `COMMIT_IN_FLIGHT` within its deadline.

## GPU snapshot hooks

GPU snapshots are turned on with `runtime.gpu_snapshot.enabled: true` in the
truss config, which needs truss 0.18.45 or later and GPU snapshots enabled for
your organization by Baseten support. With them on, Baseten sets
`SNAPSHOT_SERVER_SOCKET` in the model's container, captures the container once
it is up and starts later
replicas from that capture. `baseten.bdn.snapshot` lets the model prepare for
the capture and pick up again after it. For example, the capture holds all of
the GPU's memory, so a model can free what it can rebuild to make the snapshot
smaller, and bring it back afterwards.

A hook server answers Baseten's calls with the model's own `pause` and
`resume`. `HookServer` takes plain functions and serves them from a thread of
its own, which suits truss `load()`:

```python
from baseten.bdn import snapshot


class Model:
    def load(self):
        self.engine = build_engine()
        self.hooks = snapshot.HookServer(
            pause=self.engine.sleep, resume=self.engine.wake_up
        )
        self.hooks.start()
```

`AsyncHookServer` takes `async def` functions and serves them on the running
event loop, for code on asyncio. Both can be used as context managers, and
`close()` stops serving.

`HookServer` calls `pause` and `resume` from a thread of its own, so they
cannot await an engine that runs on another event loop, such as vLLM's async
engine inside a truss model. A truss model that serves stock vLLM uses
`vllm.start()` (below) instead.

- Run one hook server per engine process, in the process that owns the
  engine. A container with several, such as one vLLM server per model, sets
  `SNAPSHOT_ENGINE_COUNT` to their number, and Baseten pauses and resumes them
  all together. Starting more hook servers than that raises `SnapshotError`.
- `pause` runs once, before the capture. It stops GPU work and gets the model
  ready for the capture, such as by freeing GPU memory, in every process that
  uses the GPU, since the whole replica is frozen together.
- `resume` runs after the capture, in the captured container and in every
  container restored from it. It undoes what `pause` did, redoes anything that
  must be fresh after a restore, such as secrets, connections and random
  seeds, and returns once the model can serve. A replica whose capture another
  replica took never pauses, and its resume is skipped.
- A hook that raises, or runs past its time limit (below), fails the snapshot:
  the container restarts and loads the model from scratch.
- Where the container has no `SNAPSHOT_SERVER_SOCKET`, as with GPU snapshots
  off or outside Baseten, `start()` logs one line and the hooks are never
  called, so the same code runs everywhere.

The capture waits until the model's health check passes. A start script that
starts its hook server before the server it launches is fully up, such as one
that starts several GPU worker processes, also holds the capture until
everything is loaded:

```python
with snapshot.HookServer(
    pause=pause_all, resume=resume_all, hold_capture=True
) as hooks:
    server = subprocess.Popen(["uvicorn", "app:app", "--workers", "4"])
    wait_for_workers(4)  # every worker is loaded
    hooks.ready_for_capture()
    server.wait()
```

Start the hook server before the model server: once the health check passes,
Baseten waits only 30 seconds for the hooks before it captures without them.

Baseten bounds each step:

| Step | Limit | Past the limit |
| --- | --- | --- |
| From the container's start until the capture can begin | 10 minutes | No snapshot; the model keeps serving |
| `pause` | 60 seconds | The container restarts and loads the model from scratch |
| `pause`, the capture and `resume` together | 2 minutes | The same |
| `resume` in a restored container | 60 seconds | The same |

A `resume` that reloads a large model's weights may not fit in 60 seconds, so
free in `pause` only what comes back well within that, such as the KV cache.

### vLLM

The adapter runs inside vLLM's own server. A custom server starts that server
from its start command or a start script, and a truss model starts it from
`load()`. A model that builds vLLM's engine itself writes its own `pause` and
`resume`.

A custom server that runs stock vLLM gets `pause` and `resume` without writing
them. Install `baseten-bdn` in the image, and start vLLM through
`baseten.bdn.snapshot.adapters.vllm` with the arguments you would pass to
`vllm serve`, plus `--enable-sleep-mode`:

```yaml
docker_server:
  start_command: python -m baseten.bdn.snapshot.adapters.vllm Qwen/Qwen3-8B --enable-sleep-mode
```

`pause` turns new requests away with 503, waits for the running ones and frees
vLLM's KV cache. `resume` brings the KV cache back and lets requests in again.
A long stream or an open realtime connection holds the pause until it ends, and
one that outlasts the pause's time limit means no snapshot is taken. The log
says how many requests the pause still waits for.

To free the weights too, call `serve` from a start script:

```python
# start.py, run as: python start.py Qwen/Qwen3-8B --enable-sleep-mode
import sys

from baseten.bdn.snapshot.adapters import vllm

if __name__ == "__main__":
    vllm.serve(sys.argv[1:], release="weights,kv_cache")
```

`resume` then reloads the weights from the model's files, so they must load
within its time limit. With speculative decoding by a draft model, or for an
embedding model with Sentence-Transformers Dense layers, only the KV cache is
freed, since the reload would not bring those back.

A truss model starts vLLM from `load()` with `vllm.start`, which takes the
same arguments and `release`. It runs vLLM with the hooks in a child process
and returns once vLLM is healthy. `forward` passes a request on to vLLM and
returns vLLM's answer, a 503 while a capture is in progress included, and
streams it for `"stream": true`:

```python
from baseten.bdn.snapshot.adapters import vllm


class Model:
    def load(self):
        self.vllm = vllm.start("Qwen/Qwen3-8B --enable-sleep-mode")

    def is_healthy(self):
        return self.vllm.running

    async def predict(self, request):
        return await self.vllm.forward("/v1/chat/completions", request)
```

Pause frees only vLLM's memory, so the model itself must not use the GPU.

- Supports vLLM 0.17.0 and later, with one API server and no data parallelism.
- A server the hooks cannot serve, such as one without `--enable-sleep-mode`,
  in gRPC or headless mode, or with the Rust front end, stops with an error
  before it listens.
- Where the container has no `SNAPSHOT_SERVER_SOCKET`, vLLM runs as
  `vllm serve` would.

### SGLang

The SGLang adapter works the same way: it runs inside SGLang's own server.
Start SGLang through `baseten.bdn.snapshot.adapters.sglang` with the arguments
you would pass to `sglang serve`, plus `--enable-memory-saver`:

```yaml
docker_server:
  start_command: python -m baseten.bdn.snapshot.adapters.sglang --model-path Qwen/Qwen3-8B --enable-memory-saver --host 0.0.0.0
```

To free the weights too, call `serve` from a start script:

```python
# start.py, run as: python start.py --model-path Qwen/Qwen3-8B --enable-memory-saver
import sys

from baseten.bdn.snapshot.adapters import sglang

if __name__ == "__main__":
    sglang.serve(sys.argv[1:], release="weights,kv_cache")
```

A truss model starts SGLang with
`sglang.start("--model-path Qwen/Qwen3-8B --enable-memory-saver")` and passes
requests on with `forward`, as with vLLM.

`resume` then reloads the weights from the model's files, so they must load
within its time limit, and SGLang must be able to reload them, which not every
checkpoint supports. Only the KV cache is freed with speculative decoding by a
draft model, with `--delete-ckpt-after-loading`, and for a ModelOpt or AutoRound
int8 checkpoint, which SGLang cannot reload.

- Supports SGLang 0.5.11 and later, serving a language model over HTTP with
  one tokenizer worker.
- A server the hooks cannot serve, such as one without `--enable-memory-saver`
  or in gRPC mode, stops with an error before it listens.
- Where the container has no `SNAPSHOT_SERVER_SOCKET`, SGLang runs as
  `sglang serve` would.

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
