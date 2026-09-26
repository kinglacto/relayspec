# Scratch cache cleanup — 2026-09-23

This directory records the authorized deletion of seven regenerated feature-tensor directories from Turing scratch. The cleanup preserves the corresponding raw rollouts, every fitted checkpoint and result, the E3 closed-form baseline caches, and the T4 cross-tokenizer bridge artifacts.

The deletion script uses an exact path allowlist, checks the expected byte and file counts, refuses to run while `yashas.kotre` has an active Slurm job, archives a compressed file inventory, and verifies that each sibling `rollouts/` directory remains after deletion.

The cleanup completed at `2026-09-23T13:37:55+05:30`. It removed exactly
2,341,650,653,184 bytes across 240,826 files. Filesystem free space increased
from 9,409,581,285,376 to 11,054,918,664,192 bytes on node08 and from
10,024,864,710,656 to 10,721,176,846,336 bytes on node09.
Post-cleanup RelaySpec project usage is 3,813,803,933,696 bytes on node08 and
4,413,085,478,912 bytes on node09, or 8,226,889,412,608 bytes combined.

- `deleted_features.tsv` is the authoritative path, byte-count, file-count,
  rollout-preservation, and inventory-hash receipt.
- `inventories/*.tsv.gz` preserves filename, byte-size, and modification-time
  metadata for every deleted file.
- `df_before.txt` and `df_after.txt` record filesystem capacity.
- `project_usage_after.txt` records the post-cleanup project-tree sizes.
- `active_jobs_before_delete.txt` is empty, recording that the account had no
  active Slurm job when deletion began.

The misleadingly named `paper_expansion_20260919/preflight/` tree was
explicitly excluded because it contains canonical matched-domain checkpoint
payloads and E3 solver-check artifacts. The original T1/T2/T4 E3 caches were
also excluded and verified present after cleanup.
