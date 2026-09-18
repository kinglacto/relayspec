# Repository cleanup and preservation — 18 September 2026

The cleanup preserves the scientific record and makes the implementation and
artifact locations explicit. No training, generation, evaluation, GPU allocation
or job cancellation was performed. Scientific reports, paper contents and measured
values were not rewritten.

## What was cleaned

| Location | Removed files | Logical bytes removed | Scope |
|---|---:|---:|---|
| Local repository | 1,213 | 55,351,185 | Regenerable bytecode/test caches, obsolete local wheel-resolution utilities, an editor log, two LaTeX intermediates, one unused pre-Phase-1 benchmark-preflight directory |
| Local model weights | 23 | 30,612,167,838 | Weight files under `model_staging/`; manifests, tokenizers and configuration files retained |
| Abandoned Git object payloads | 20,308 | 7.17 GiB | Orphaned LFS/loose objects from the unfinished add; the root repository had no commits, refs or tracked files |
| node06 project | 16 | 26,953 | Regenerable Python bytecode with retained source |
| node07 project | 34 | 494,272 | Regenerable Python bytecode with retained source |
| node08 project | 134 | 1,110,383 | Regenerable Python bytecode with retained source |
| node09 project | 596 | 7,244,480 | Regenerable Python bytecode with retained source |
| node12 project | 0 | 0 | Left untouched because of filesystem I/O errors |

These are file-length totals, not a filesystem free-space measurement. Exact paths,
reasons and SHA-256 hashes are in [local_cleanup.json](local_cleanup.json) and
[remote_cleanup.json](remote_cleanup.json). No scientific tensor, checkpoint,
rollout, measurement, feature cache, installed environment, or compilation cache
was removed. The scheduler reported no account jobs before remote cleanup. The
local model weights were removed after earlier audits confirmed `model_staging`
project directories on Turing nodes08/09; the live SSH lookup was unavailable
during final deletion because the cluster hostname temporarily failed DNS.
Manifests and configuration files remain so the weights can be re-fetched.

The unused local directory removed was
`experiments/dflash_qwen3_4b_gsm8k_benchmark_preflight_20260905/`. A reference scan
found no surviving implementation/report dependency on it. The separate early
Transformers validation note is retained because baseline provenance refers to it.

The old `tools/build_directory_structure.py` had source-deletion side effects.
It is now a compatibility wrapper around the safe indexer; generating an index
no longer deletes sources or edits historical synchronization inventories.

## What was recovered

- **700 distinct remote source revisions**, totaling 12,069,445 bytes, were
  preserved under `remote_sources/<node>/experiments/...`: 602 revisions whose
  path was missing locally and 98 that differed from the local code. These are
  revision counts, not necessarily distinct original paths. Identical
  path-and-hash pairs across nodes were stored once. Each recovered file was
  checked against the hash obtained during the remote inventory. Existing
  executable code was not overwritten by an older or node-specific revision.
- **11 KiCad FP32 measurement files** were copied into the canonical local
  `experiments/dflash_transformers_20260912/measurements/` directory: all eight
  full-128 shards, two one-prompt comparisons and the stopping-output check.
  Every copy matches its remote SHA-256. These are existing results, not reruns.
- Remote file metadata was checked within the user's project roots on nodes
  06/07/08/09/12. Other users' directories and unrelated projects were not read.

Receipts: [recovered_sources.json](recovered_sources.json),
[recovered_measurements.json](recovered_measurements.json), and
[remote_inventory.json](remote_inventory.json).

Weight deletion receipt: [local_model_weight_removal.json](local_model_weight_removal.json).
Git-object deletion receipt: [orphan_git_objects_removal.json](orphan_git_objects_removal.json).

## Phase 1 and Phase 2 coverage

[study_provenance.md](study_provenance.md) maps all **41 Phase 1 paper-scoped reports**
and the later extensions/Phase 2 study groups to code and evidence collections.
There are **58 report/study-group entries**, all with existing local code and
evidence; these are not counts of independent fits or evaluations.
[coverage.md](coverage.md) inventories all **86 retained experiment families**,
including shared helpers and historical studies outside the current paper scope.

Every recorded code/evidence path is retained in the JSON versions of those maps.
Remote checkpoint candidates and their sizes are in the remote inventory. A
candidate is identified by path/type: this audit did not load or validate tensor
contents, count every expected feature shard, or establish that every historical
model checkpoint remains recoverable.

Older experiment directories remain where imports, source hashes, training caches
and reports expect them. For example, Phase 1 still imports early cross-size
runtime and data helpers. Renaming or deleting those directories by date would
break reproduction. Dated backups and pinned source copies remain provenance,
not new experimental repetitions.

## Preservation checks and limitations

| Check | Outcome |
|---|---|
| Existing local scientific/source paths inventoried before cleanup | 27,655 |
| Explicit disposable removals among those paths | Five: three unused preflight files and two LaTeX intermediates |
| Unexpected missing paths | 0 |
| Changed retained paths, measured by size and modification time | 0 |
| Historical cross-size source/output verification | Passed: 22 pipelines/controls, 128 sequences each, pinned hashes intact |
| Historical LoRA pinned source snapshots | 52/52 match their saved hashes |
| Historical LoRA pinned measurement files | 97/97 match their saved hashes |
| Phase 2 paper evidence manifest | 101/101 files match saved hashes |
| Recovered FP32 measurements | 11/11 match remote hashes |
| Root `.git` after orphan cleanup | 1.8 MiB configuration/metadata; no commits or tracked files |

One pre-existing provenance difference remains explicit:
`dflash_lora_pilot_20260906/safe_benchmark_worker.py` has verifier-audit methods added
after its original snapshot. The pinned copy in `dflash_lora/src/runtime/` still
matches the historical hash, as do all recorded measurement files. The legacy
`study.py verify` also insists that today's backing source equals the historical
snapshot, so it reports this difference. Neither version nor the recorded hash
was overwritten to force that check to pass. See
[lora_source_mismatches.json](lora_source_mismatches.json).

**Node12 is not certified complete.** The metadata scan encountered 158 I/O errors,
including older source/data families and several unreadable directories. The
errors are recorded in `remote_inventory.json`. No deletion was attempted there,
and historical backups and readable copies on other nodes were preserved. A claim
that all remote tensor shards are intact would require a separate recovery audit.

## Navigation and maintenance

- Start at the root [README](../../README.md), then use the
  [directory catalogue](../../directory_structure.md).
- `tools/audit_research_artifacts.py` refreshes local coverage; `--remote` performs
  another read-only remote metadata scan.
- `tools/map_phase_studies.py` refreshes the explicit study-to-code map.
- `tools/index_research_workspace.py` rebuilds the directory catalogue.
- `tools/recover_audited_sources.py` preserves the exact hash-pinned source
  recovery plan without replacing active experiment implementations.
- `tools/cleanup_research_workspace.py` is restricted to disposable file classes.
  Its completed cleanup receipts prevent repeating a destructive pass under the
  same audit identity.

Paper builds and result-report generators were not run during this cleanup; they
can change scientific document snapshots and are outside a file-organization task.
