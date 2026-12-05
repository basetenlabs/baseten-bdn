# Real-writer chunkmap fixtures

Segments and a folded JSONL chunkmap produced by the Rust writer, not hand-built, so the
SDK reader is tested against the bytes the writer emits.

- Generator: `rust/bdn/tests/fixture_dump.rs` (ignored test) in basetenlabs/baseten at
  origin/master `cbdbbdf4fa2`, run in the `bdn-dev` Lima VM:
  `FIXTURE_DIR=/tmp/fx cargo test --test fixture_dump -- --ignored`.
- That commit does not compile as is: `chowderfs.rs` `put_chunkmap` builds a `RemoteError`
  without the `reason` field. The dump ran in a throwaway worktree with `reason: None` added
  there (never committed or pushed).
- `INDEX.txt` lists each file's total content size and the writer's own digest string.
- Files: `single.seg0.cmap` (one segment), `hole.seg0.cmap` (holes), `hole.folded.jsonl`
  (the same file as a JSONL chunkmap), `chain2.seg{0,1}.cmap.zst` (two-segment chain,
  zstd-compressed because segment 0 is 8 MiB).
