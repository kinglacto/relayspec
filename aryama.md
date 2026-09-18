# Aryama's shared rollout and cache inventory

Read-only audit: **13 September 2026**. This document inventories saved data that may be reusable for our speculative-decoding work. Nothing was copied, modified, or launched for training or evaluation.

## Paths and access

The useful collections found in this audit are on **node07**. Every relative path below starts at:

```text
/tmp/aryama.murthy/
```

The handoff README also documents `/scratch/aryama.murthy/` on node07 and `/scratch/node07/aryama.murthy/` from the login node. The audit itself used `/tmp/aryama.murthy/` inside node07 allocations.

`yashas-handoff-20260912/README.md` states that recursive access was explicitly granted to `yashas.kotre` on node07. Directory permission checks confirmed read, traversal, and write access at the root. This does not establish that every symlink destination is accessible.

**Verification limits:** file counts and sizes are an inventory, not a complete integrity or training-readiness check. Tensor payloads were not deserialized. Sizes use binary units (GiB and MiB). Do not sum the collections as unique data: overlap, links, and reused examples have not been fully audited. Different scans returned different counts for some newer collections; treat those inventories as snapshots, not immutable manifests.

## 1. Most relevant: 16,384 Qwen8B rollouts and paired features

| Path | Contents | Verified amount |
|---|---|---|
| `transfer-reproduction-20260907/work/common/rollouts/train/` | Saved Qwen8B-generated training sequences in JSONL shards, with accompanying generation metadata | **16,384 rows**, **128 JSONL shards**, 228,540,818 JSONL bytes, approximately **218 MiB** |
| `transfer-reproduction-20260907/work/common/rollouts/train/00000.meta.json` | First-shard generation metadata: example count, token counts, engine, generation limits, job identifier, and hash | 128 examples in this shard; output cap **4,096**, context limit **5,120**; vLLM `0.28.0+cu129`; 128 active sequences and a 1,024-request queue window |
| `transfer-reproduction-20260907/work/cache/features/train/` | Paired Qwen8B/Qwen4B training feature shards | **256 `.pt` files**, 359,440,490,112 bytes, approximately **335 GiB** |
| `transfer-reproduction-20260907/work/cache/setup/data_contract.json` | Feature selection contract and aggregate counts | **16,384 examples**, **21,547,858 full tokens**, **5,398,695 sampled positions** |

The feature contract uses **25% sampling**: one randomly chosen position per group of four, separately within prompt and response segments, with the final partial group included. Selection uses seed 42 and stays fixed across models and epochs. The recorded five layer indices are `[1, 9, 17, 25, 33]`. The cache is **not dense**.

This is the strongest candidate for reusing data in our **8B → 4B feature-matching experiments**. The rollout cap is a maximum, not the length of every response. The full-token count includes prompt tokens; it is not a response-token count.

The newer Qwen collection's provenance identifies these rollout shards as its source and identifies the teacher as Qwen3-8B with **no target adapter**. These features therefore do not substitute for features from a LoRA-adapted target.

## 2. Newer Qwen and Llama collections

| Path | What it contains | Observed inventory | What remains unverified |
|---|---|---|---|
| `relayspec-auf-20260911/main-q8-n4096/features/` | Qwen feature collection, including a `features/8/train/` branch | **4,171 tensor files**, 224,074,150,057 bytes, approximately **209 GiB** | The total is not a verified unique-example count; every tensor's role and completeness were not audited |
| `relayspec-auf-20260911/main-q8-n4096/provenance.json` | Source rollout paths/hashes and teacher provenance | References the reproduction rollouts above | Compatibility with our exact current training input contract |
| `relayspec-auf-20260911/main-q8-n16384/features/` | Another Qwen feature collection | **4,096 tensor files**, 221,327,183,872 bytes, approximately **206 GiB** | **The directory name does not prove 16,384 complete examples** |
| `relayspec-auf-20260911/validation-q8-n1024/` | Qwen validation collection, with saved rollout JSON and feature files | An initial scan found 1,041 selected artifact files totalling approximately **51 GiB** | Count included several artifact types; unique validation examples and completeness were not independently verified |
| `relayspec-auf-20260911/main-l3-n4096/` | Partitioned Llama training data, generation metadata, and feature tensors | A later scan found **8,192 `.pt` files**, 319,890,704,384 bytes, approximately **298 GiB** | Unique examples, paired-feature coverage, and completeness across all partitions |
| `relayspec-auf-20260911/main-l3-n4096/part-0/train-generation.json` | Teacher and generation provenance for one partition | Teacher **`unsloth/Llama-3.2-3B-Instruct`**, revision `006f5dcd1393c3add266de40994ba96225e9689d`; **512 records**, **no target adapter** | This one partition does not establish all partitions' contracts |
| `handoff-transfer-20260911/cross-full4096/` | Cross-transfer collection containing features and trained artifacts | A filtered recursive scan counted **8,256 `.pt` files**, approximately **337.5 GiB** | This is **not a pure feature-cache size** or a verified 4,096-example dataset count |

The Qwen collections are candidates for CE/AUF experiments, while the Llama collection may support cross-family work. Their names alone do not establish model compatibility or sufficient cached supervision.

## 3. Small 512-example pilot

| Path | Contents |
|---|---|
| `rs-q512/common/rollouts/train/` | Four JSONL rollout shards and accompanying metadata files; a 512-example pilot |
| `rs-q512/cache/manifest.json` | Marks the cache complete, with **512 examples** and **164,288 sampled positions** |
| `rs-q512/cache/setup/data_contract.json` | Same 25% stratified sampling rule; **655,639 full tokens**, five layer indices `[1, 9, 17, 25, 33]` |
| `rs-q512/cache/features/train/` | Pilot training features |
| `rs-q512/cache/validation/` | Dense/sample comparison artifacts and validation records; also contains explicitly failed compiled-check subdirectories |
| `rs-q512/pilot_contract.json` | Pilot scope: 512 training examples, three epochs, eight evaluation prompts, evaluation output cap 512 |
| `rs-q512/export/` | Exported mapper/drafter model and export check |
| `rs-q512/fit/` | Saved training state and final checkpoint |

The pilot contract says these were the first four complete freshly generated shards from its source run. It is useful for small compatibility checks, but should not be counted as independent additional data without an overlap audit. The **512-token evaluation cap** in this contract is not evidence that its training generation cap was 512.

## 4. Older short-sequence feature caches

All paths in this table are under:

```text
factorspec-runtime-20260826/relayspec/feature-caches/
```

Counts and sizes below come from each `cache-index.json`. For each listed collection, the first referenced tensor existed and matched its indexed byte size. All shards were **not** hashed or loaded.

| Cache directory | Target / teacher interface | Training examples | Validation examples | Indexed size | Recorded maximum sequence length |
|---|---|---:|---:|---:|---:|
| `numina-dflash8b-27723` | Qwen3-8B / 4B DFlash | 32,768 | 1,024 | **272.7 GiB** | 192 |
| `numina-dflash14-small-27926` | Qwen3-14B / 4B DFlash | 2,048 | 1,024 | **30.4 GiB** | 192 |
| `numina-eagle3-8b-27783` | Qwen3-8B / 4B EAGLE-3 | 2,048 | 1,024 | **24.8 GiB** | 192 |
| `numina-eagle14-small-27927` | Qwen3-14B / 4B EAGLE-3 | 2,048 | 1,024 | **30.4 GiB** | 192 |
| `composition-math-v2-27959` | Qwen3-8B / 4B DFlash; math collection | 2,048 | 2,048 | **30.0 GiB** | 192 |
| `composition-mixed-v2-27966` | Qwen3-8B / 4B DFlash; math/Dolly mixture | 2,048 | 2,048 | **27.1 GiB** | 192 |
| `downscale-full-28448` | Qwen3-0.6B / 4B DFlash | 512 | 128 | **1.7 GiB** | 192 |
| `codecal-eagle8b-28587` | Qwen3-8B / 4B EAGLE-3; code-instruction calibration | 512 | 128 | **2.4 GiB** | 192 |

Each index contains model revisions, feature dimensions, split counts, source hashes, per-record tensor paths, and token counts. Per-rank indexes and `output-norm.pt` are also present.

The recorded representation is **raw target-layer features paired with a teacher interface output**, rather than necessarily all five raw source-model layers. The indexes specify that DFlash predictions must use the saved output normalization; EAGLE-3 uses identity normalization. Consequently, these are not automatically drop-in replacements for our paired raw-layer caches or CE/AUF inputs.

The target layer selections are `[1, 9, 17, 25, 33]` for Qwen8B, `[1, 10, 19, 28, 37]` for Qwen14B, and `[1, 7, 13, 19, 25]` for Qwen0.6B. The **192-token limit is a short cached-sequence limit**, not evidence of 4k saved responses.

Smaller pilot cache directories also exist. They were not treated as additional independent datasets.

## 5. Handoff, models, and evaluation data

| Path | Contents and relevance |
|---|---|
| `yashas-handoff-20260912/README.md` | Access instructions, shared path layout, project branches, and the state of the handed-off work |
| `yashas-handoff-20260912/acl-verification.json` | Recorded verification of the access grants |
| `yashas-handoff-20260912/control/` | Shared control source, configurations, outputs, and reports; not itself a training feature cache |
| `yashas-handoff-20260912/control/outputs/eval_manifest_full_v4.json` | Saved evaluation manifest; contents were not fully audited for reuse |
| `relayspec-auf-20260911/workloads-20260911/` | `math`, `gsm`, `code`, and `chat` evaluation prompt collections, each with development, confirmation, and warmup JSONL files |
| `relayspec-auf-20260911/workloads-20260911/provenance.json` | Source datasets and split provenance: MATH test, GSM8K test, LiveCodeBench releases, and ShareGPT-derived UltraFeedback instructions; records 128 development, 128 confirmation, and four warmup prompts per workload |
| `relayspec-auf-20260911/models/` | Llama target/drafter model artifacts |
| `handoff-transfer-20260911/prepared.json` | Setup metadata referencing a Qwen4B target and `witcheer/qwen3-4b-gsm8k-grpo` adapter; **not evidence that a complete adapted-target feature cache exists** |
| `handoff-transfer-20260911/gpu-matched-references/` | Reference-generation artifacts for Qwen, Llama, and cross-transfer evaluations |
| `handoff-transfer-20260911/optimized-ar128-20260912/` | AR measurement artifacts; not a rollout-training dataset |

The workload confirmation sets are designated for evaluation, not training. The handoff also distinguishes completed measurements from unfinished exactness/evaluation work. The presence of outputs does not make every associated result valid for our benchmark.

## 6. Other nodes checked

The initial search was bounded in depth and output count and skipped environment/source-noise directories. “Not found” below means **not identified in that scan**, not proof that no deeper artifact exists.

| Node | Relevant observations |
|---|---|
| node01 | Qwen model caches, runtime directories, and a `novelty-distill` cache area; no reusable rollout/feature collection confirmed |
| node02–03 | Primarily runtime/Hugging Face cache directories in the inspected scope |
| node04 | Runtime, Hugging Face, and dataset-cache directories; no rollout/feature collection confirmed |
| node07 | Main shared rollout and feature collections detailed above |
| node10 | `novelty-distill/teacher-cache/` was empty in the inspected directory; no teacher feature files found there |
| node11 | Many older coding/AIME evaluation and calibration artifacts, including LiveCodeBench prediction files and manifests; Qwen3-4B model cache also present. No current-pipeline training-cache compatibility established |
| node12 | Primarily older experiment directories and Hugging Face/runtime caches in the inspected scope |
| node14 | Older `staropd-vllm` run directories; no relevant training cache confirmed |
| node05, node08, node09 | `/tmp/aryama.murthy/` was absent in the preceding directory-access audit |
| node06 | Could not inspect: node drained |
| node13 | Could not inspect: node reserved |
| node15–18 | Could not inspect: account/partition access rejected by the scheduler |

## 7. What can actually save us work

**The clearest candidate is the 16,384-example Qwen8B rollout collection and its 25%-sampled paired Qwen8B/Qwen4B features.** It could avoid new generation and feature extraction for compatible cross-size experiments.

For actual reuse, compare the saved model revisions, tokenizer/prompt contract, token sequences, layer indices, normalization, sampling, and dataset split against the intended experiment. A small tensor/input compatibility check is still required. The audit did not establish that any collection is a complete replacement for our current LoRA-adapted target caches.

Keep saved evaluation prompts separate from training, and do not count similarly named collections as independent examples without checking their provenance and overlap.

## Refresh: selected T2–T4 cohort, 15 September 2026

Read-only access now works through `/scratch/node06/aryama.murthy/` and `/scratch/node07/aryama.murthy/` on the login node. This refresh inspected the named modern rollout collections, not every file on every node.

| Collection | Actual unique saved trajectories | Overlap with our selected 16,384 training IDs | Reuse status |
|---|---:|---:|---|
| node06/node07 `relayspec-auf-20260911/main-l3-n4096/part-*/train.json` | 4,096 | 4,096 | T3 candidates; all eight node06/node07 train files are byte-identical, so these are one cohort, not 8,192 examples. Teacher revision matches Llama-3.2-3B; responses reach 4,096 tokens, but the partition generation metadata omits the cap. Prompt-template and generation-contract audit remains required. |
| node07 `handoff-transfer-20260911/cross-full4096/chunks/*/train.json` | 4,096 across 64 chunks | 4,096 | T4 candidates; all generation records specify Llama-3.1-8B revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, output cap 4,096, temperature 0 and seed 42. Exact prompt-template audit remains required. |
| node07 `handoff-transfer-20260911/origin-math-full/setup/train.json` | 4,096 prompt records | 0 | Different training cohort; not a replacement for the selected cohort. |

The already imported T2 set contains 4,096 original Qwen4B trajectories, audited against the exact selected prompt token IDs and target revision. Its source is our `phase2_shared_audit/T2/cohort.json`. No bulk missing-rollout generation had been launched at this refresh. The 16,384 Qwen8B trajectories in section 1 are T1-target trajectories; they do not replace Qwen4B/Llama target generations. No complete 16,384-target-trajectory replacement for T2, T3 or T4 has been established by this audit.

**Reuse completed, 15 September:** CPU job34177 imported all4,096 T3 and all4,096 T4 trajectories. T3's sole prompt difference was the date; pinning `date_string="11 Sep 2026"` produced exact token matches on every record. T4 matched directly. No trajectory was truncated or regenerated. T3's original metadata still does not explicitly record its generation cap; all reused responses contain at most4,096 tokens. This distinction remains in the saved reuse audit.
