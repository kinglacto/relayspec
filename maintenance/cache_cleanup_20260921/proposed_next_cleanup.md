# Proposed cache cleanup — no deletions performed

Checked 2026-09-21T06:26:33.783834+00:00. Usage covers our spec_decode subtree; filesystem free space includes all users. Node12 usage is a lower bound because du reported I/O errors.

| Node | Our usage (TiB) | Filesystem free (TiB) |
|---|---:|---:|
| node06 | 2.22 | 9.75 |
| node07 | 0.50 | 9.33 |
| node08 | 4.71 | 8.86 |
| node09 | 4.46 | 9.30 |
| node12 | 1.01 | 12.27 |

## First candidates

Delete only derived `features/*.pt` in the following E2 LoRA collection directories; retain rollouts, capture/index/provenance metadata, manifests, fitted models, optimizer checkpoints, exports and every measurement. All 34 LoRA fit jobs have completed, and the completed export audits are already recorded. E2 evaluation reads exported weights and evaluation prompts. E3 regression reads cross-transfer manifests/features only; E4 profiling and E5 long-output serving consume models/checkpoints/tokenizers/evaluation prompts, not these LoRA feature tensors. No remaining planned fit depends on these tensors. Repeating a LoRA fit would require feature recapture from preserved rollouts.

| Node | Scope | GiB | Exact feature directory |
|---|---|---:|---|
| node08 | 4b_nanocoder | 40.72 | `/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/4b_nanocoder/457c49a275be8ec84214c9a655a617bbbd35ae0e9fd6c7aef1429dc927c83690/features` |
| node08 | 8b_codealpaca | 46.55 | `/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/8b_codealpaca/4f9a2fc67a2dd369dbcb41b15786f9dd53f0be1befb5e83e7082dd89015d942c/features` |
| node08 | 4b_math | 14.65 | `/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/4b_math/b71ac7762038935508aca3982fa516c26c285f0572b9c6aa564f8454a5f88050/features` |
| node08 | 8b_math | 25.36 | `/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/8b_math/08898c447a4f8bc6a8df938b69d708a3b2553b9e0fb4789c1a5135d410dfac6a/features` |
| node09 | 4b_kicad | 452.23 | `/scratch/node09/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/4b_kicad/415003e99be2c2df12437bbc8d72638909f8c9991af0cee576d21f69e5f1e2be/features` |
| node09 | 4b_math | 14.65 | `/scratch/node09/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/4b_math/b71ac7762038935508aca3982fa516c26c285f0572b9c6aa564f8454a5f88050/features` |

Total candidate tensor-directory footprint: **594.16 GiB**. Exact bytes freed by removing only tensor files may be slightly smaller.

This is a shortlist, not a deletion receipt. Immediately before deletion, recheck running/queued scripts and open-file references, preserve row metadata, verify every saved rollout against its feature record, and check for intervening new training requests.

## Preserve

- All T1/T2/T4 original and new paired-feature caches: ongoing fitting and/or future E3 regression.
- T4 alignment caches: required by pending feature capture.
- Model weights, LoRA adapters, tokenizers, fitted maps, raw rollouts and results.
- Old large node06/node07/node12 caches: source-token/duplicate provenance has not been established for deletion. Node12 has I/O errors; do not treat its partial inventory as complete.
