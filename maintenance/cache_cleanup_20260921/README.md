# Scratch-cache dependency audit and cleanup — 21 September 2026

User authorized listing unused caches and deleting the least important ones while E2 continues. This cleanup changes storage only, not experimental results or training/evaluation code.

## Deleted first: completed historical LoRA MSE paired features

Only `.pt` files under these exact directories were removed. All paths are relative to `/tmp/yashas.kotre/spec_decode` on the stated node.

| Node | Directory | Allocated GiB removed | Decision |
|---|---|---:|---|
| node08 | `experiments/dflash_mse100_20260914/paired/math` | 44.40 | Unused GSM8K MSE100 derived features |
| node08 | `experiments/dflash_mse100_20260914/paired/nanocoder` | 58.99 | Unused NanoCoder MSE100 derived features |
| node09 | `experiments/dflash_mse100_20260914/paired/kicad` | 711.81 | Unused KiCad MSE100 derived features |
| node08 | `experiments/dflash_mse50_20260914/paired/math` | 22.30 | Unused GSM8K MSE50 derived features |
| node08 | `experiments/dflash_mse50_20260914/paired/nanocoder` | 29.59 | Unused NanoCoder MSE50 derived features |
| node09 | `experiments/dflash_mse50_20260914/paired/kicad` | 355.98 | Unused KiCad MSE50 derived features |
| **Total** | **768 tensor files** | **1,223.06 GiB = 1.194 TiB** | Verified deleted |

The historical fitted models, exports, measurements, summaries, source code, adapters and original token sequences remain. Repeating these old MSE fits would require recapturing the deleted hidden-state pairs from the preserved tokens; it would not require decoding new rollouts. Existing results and checkpoint evaluations do not require these features.

## Dependencies deliberately preserved

| Planned work | Required data/artifacts preserved |
|---|---|
| E2: new 4B/8B LoRA subset fits and placement controls | Bound manifests, historical `dflash_decay32_20260912/features` and `dflash_qwen8b_20260913/features`, newly collected target-specific rollouts/features, all fit checkpoints |
| E2: T1/T2/T4 subset fits | T1 `dflash_mse50_20260914/cache/prompt_response/T1`; T2/T4 `dflash_phase2_remaining_20260915/artifacts/<pair>/features`; new collection directories and paired source/target features |
| E3: closed-form regression | Full original-cohort canonical feature manifests and the T1/T2/T4 caches above; not the deleted LoRA MSE pairs |
| E4: tokenizer-bridge profiling | Target/source tokenizers, pinned bridge code, evaluation cohorts, original and new mapped checkpoints |
| E5: long-output vLLM | Canonical folded checkpoints/exports, target weights, target LoRAs, tokenizers, prompt cohorts, serving configuration and runtime |
| Historical evidence | All fitted checkpoints, per-prompt measurements, raw rollouts, source-data manifests and scientific reports |

**Important distinction:** the preserved MSE50 **cross-transfer** `cache/prompt_response/T1` directory is different from the deleted MSE50 **LoRA** `paired/{math,nanocoder,kicad}` directories. Expansion code references the former and `sampling.py`; those references do not consume the latter.

Other large caches and all model/runtime caches were retained in this pass. Inventory of nodes06/07/12 is in `other_nodes_inventory.txt`; there were no deletions on those nodes. Their large feature directories may contain original token sequences or serve as shared sources, so they were not approved for deletion based solely on age or size.

## Evidence and deletion checks

- Read current E2–E5 entry points, selected-feature manifests, original-cohort regression bindings and serving-export preparation.
- Saved all 15 pending/running same-account batch scripts in `queued_scripts.json`; none referenced MSE100. The relevant expansion import/data paths do not consume LoRA MSE50 pairs.
- Audited all **24,576 paired records** across six caches (4,096 per directory): each saved source file and source row exists; its original token hash and total sequence length match the paired record. Tensor shapes match on both sides. No new GPU computation was performed.
- Scanned expansion source/JSON/shell files, filesystem symlinks and live same-account process commands, open descriptors and memory mappings. No dependency on the deleted directories was found. MSE50 family-wide references were manually resolved to the separate cross-transfer cache and sampling code before its paired-only deletion.
- Before unlinking, checked file ownership, exact allowed parent path, extension, inode, size and modification time; checked source preservation and live references again.
- Preserved full row metadata, positions, token hashes, source references and file inventory in the remote node-specific `maintenance/cache_cleanup_20260921/*_audit.json.gz` archives. These are metadata archives, **not tensor backups**.
- Local `node*_deletion.json` and `node*_mse50_deletion.json` receipts list every removed file. Each deleted cache retains a `CACHE_REMOVED.json` notice and its historical JSON metadata.
- Final space measurements are in `space_after.txt`. Live jobs continue; new data and other users can change filesystem free space while it is measured.

## Space after cleanup

| Node | Our `spec_decode` usage (TiB) | Filesystem free (TiB) | Note |
|---|---:|---:|---|
| node06 | 2.22 | 9.75 | No deletions |
| node07 | 0.50 | 8.83 | No deletions |
| node08 | 3.59 | 9.99 | Active E2 node |
| node09 | 4.46 | 9.31 | Active E2 node |
| node12 | 1.01 | 12.27 | Partial count; filesystem I/O errors |

## Completed E2 LoRA cleanup (21 September)

Following explicit user approval, removed 24,566 derived feature tensors: 127.28 GiB on node08 and 466.88 GiB on node09, total **594.16 GiB**. Exact full/prompt/response token sequences and collection fingerprints matched separately preserved rollouts for every tensor. Source rollouts were rehashed before removal; inode, size and modification time were rechecked. Live process descriptors and memory maps were checked before mutation, and queued same-account scripts had no pending E2 LoRA fitting/collection dependency. Every checkpoint, result, source rollout and metadata file remains. Repeating these completed fits would require recapturing features.

Evidence: `node08_e2_lora_audit.json.gz`, `node09_e2_lora_audit.json.gz`, `e2_lora_delete_release.json`, and per-node `*_e2_lora_deletion.json` receipts. No cross-transfer features were removed in this pass.
