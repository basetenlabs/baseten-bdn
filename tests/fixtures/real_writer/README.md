# Real-writer chunkmap fixtures

Segments and a folded JSONL chunkmap produced by the volume writer, not hand-built, so the
SDK reader is tested against the bytes the writer emits.

- Produced by the volume writer's own chunkmap code; the files are its output, unmodified.
- `INDEX.txt` lists each file's total content size and the writer's own digest string.
- Files: `single.seg0.cmap` (one segment), `hole.seg0.cmap` (holes), `hole.folded.jsonl`
  (the same file as a JSONL chunkmap), `chain2.seg{0,1}.cmap.zst` (two-segment chain,
  zstd-compressed because segment 0 is 8 MiB).
