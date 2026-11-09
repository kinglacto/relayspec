# X5: learning-rate sweep on the paper's two Qwen3-8B LoRA targets, maps vs direct update (pre-registered 2026-11-09; written before any X5 output)

Plan row **X5** ([`../../plan.md`](../../plan.md)). The user parked X5 at 19:50 and released it at about 21:10 ("use all 6 GPUs and finish it off"), through the lead.

**Question (UbxB W1).** Does the learning-rate picture of Qwen3-4B DFlash hold on a second model size, Qwen3-8B DFlash? That picture comes from L1 plus X4, five 4B LoRA targets:
- the maps peak near 1e-4 (fitted optimum 1.45e-4);
- the direct fusion update peaks about 10× higher (fitted optimum 1.54e-3).

**Targets.** The paper's two Qwen3-8B LoRA targets, both included whatever the outcome:
- math/GSM8K: `sumitdotml/lora-and-friends` @6c91e190, `attention_only/seed-0/step-3169`;
- CodeAlpaca: `lovepon/Qwen3-8B-code_alpaca-lora` @c0b5f6ed.

The drafter is `z-lab/Qwen3-8B-DFlash-b16` @9b41424b. The paper experiment is `experiments/dflash_qwen8b_20260913`, with the 8B E2 placement fits made by `experiments/paper_expansion_20260919/fit_lora.py --size 8b`.

## 1. What exists, and what has to be regenerated

- **Present on node09** (`/tmp/yashas.kotre/spec_decode/model_staging`, receipt of `node_stage_20261106`):
  - the Qwen3-8B target and the 8B drafter;
  - all paper code (bundle).
- **Not staged on any node:** the two 8B target LoRAs. Stage G0 below fetches them on the login node at the pinned revisions. It uses the pinned file sets and SHA-256 of `e9_new_targets_20261107/stage_adapters.py` `EIGHT_B`, which are the paper's 8B evaluation contracts' `artifact_sha256`. The files are then copied to node09 and re-hashed there.
- **Lost (scratch purged; the 2026-10-06 backup excluded `collection/`):**
  - every 8B LoRA rollout and feature tensor, from both the original cohort of `dflash_qwen8b_20260913` and E2;
  - the E2 8B manifests.
- **Preserved:** the E2 prompt selections, unchanged and pinned in `x5_common.PINNED`:
  - `prompt_data/8b_<d>_subset{43,44}.json`, 4,096 prompts each;
  - the pools `8b_<d>_pool.json`, with 7,473 math and 18,016 CodeAlpaca prompts.

**S1-style regeneration (X5 data).** All 4,096 prompts of E2 training subset 43, per target, go through the paper's E2 collector `collect_missing.py` along its own path for 8B records it had to collect:
- **Generation:** vLLM greedy, BF16, TP1, the target LoRA live, response cap 4,096, seed 42.
- **Capture:** Transformers SDPA with the merged PEFT target. The 5 drafter target layers are concatenated into 20,480-wide BF16 features.

The manifest is then built by the paper's `bind_selected.py`:
- record length = min(len(full), len(prompt) + 4,096);
- per-record ID, prompt-token, prefix and width checks;
- decontamination against the 128 Table-2 prompts.

**Deviation from the paper (stated, not avoidable).** The paper's E2 8B subset-43 manifest reused 2,214 math and 940 CodeAlpaca records from the original 8B cohort, which was generated with merged-PEFT Transformers DFlash. X5 regenerates those prompts with the collector's vLLM path, because their token IDs are lost. Greedy outputs can differ in places. Every one of the 20 fits uses the same X5 data, so the learning-rate comparison is unaffected. X5 does not claim to reproduce Table 2's 8B checkpoints.

**Wrappers.** Each wrapper changes only what is listed.

**`x5_s1.py`** executes `collect_missing.py` from its original path with exactly 4 source-text substitutions. Each must occur once. These are E9's substitutions 1–4:
- the rollout/contract folder base → `X5_OUT` (`s1/`);
- the vLLM/inductor/triton cache base → `X5_OUT`;
- the prompt-cohort input → `data/s1/prompt_data`, byte copies of the paper's two subset files;
- the cache-inventory input → `data/s1/cache_inventory`. The X5 inventories have the paper's `selection_contract`, with:
  - `missing_ids` = all 4,096 subset-43 IDs;
  - subset 44 = none (it is not collected).

Rebound names: `execution_guard` and `require_release`, which point to the X5 policy and X5 releases.

**`x5_bind.py`** executes `bind_selected.py` with exactly 1 substitution: the manifest loop runs over subset 43 only (`for seed,s in selected.items():` → `for seed,s in [(43,selected[43])]:`). Subset 44 is not collected. The rest is unchanged:
- both selection contracts are still read and asserted against the collection contract;
- the reuse audit is an empty approval (`data/s1/reuse/8b_<d>_empty_reuse.json`), as in E9.

Rebound: `HERE` → `s1/bind_root`, whose `prompt_data` and `cache_inventory` are symlinks to `data/s1/`.

## 2. Design

**Arms.**
- `maps_full`: the paper's five identity-initialized 4,096×4,096 maps.
- `fusion_delta`: the direct update F + ΔF, with ΔF zero-initialized.

Both have **83,886,080** trainable parameters. Both are the paper's own 8B classes (`dflash_qwen8b_20260913/model.py` `MapProjection` rank 0 and `FullDelta`). Unlike X3 (EAGLE-3), the 8B DFlash code already has the direct arm, so no substitution is needed.

**CPU check (`test_cpu.py`), with the unchanged classes on a random BF16 fusion weight of the 8B shape (4,096 × 20,480):**
- (a) at initialization the two arms' exports (`merged()` → BF16 `fc.weight`) are **bit-identical**, and equal to F;
- (b) the two forwards agree to FP32 rounding. They are not bit-identical: the maps sum five per-stream products and `FullDelta` does one product, so the summation order differs. The maximum absolute difference is reported.
- Also checked: the LR transform (below), the substitutions, and the parameter counts.
- **Result (`audit/test_cpu.json`, run before any GPU job):**
  - exports bit-identical: yes;
  - parameters 83,886,080 / 83,886,080;
  - forward, 4 random inputs, BF16 autocast: not bit-identical. Max |diff| is 0.0625 on outputs of magnitude ≤ 13.2, relative L2 difference 0.37%. This is BF16 rounding of the five partial products. It is the paper's code for both arms, the same classes L1 and X4 used at 4B.

**Grid.** LR ∈ {3e-5, 1e-4, 3e-4, 1e-3, 3e-3}, the L1/X3/X4 grid. 2 kinds × 5 learning rates × 2 targets = **20 fits**.

**Training.** The paper's `fit_lora.py --size 8b`, the E2 8B recipe, unchanged:
- AUF loss, 32 anchors, 4,096 examples, one epoch = 512 updates;
- global batch 8 = 2 GPUs × microbatch 2 × accumulation 2;
- AdamW with weight decay 0, 5% warmup + cosine, clip 1, seed 42;
- final checkpoint, paper `export()`.

The model module is the 8B one (`load_model(size='8b')` → `dflash_qwen8b_20260913`). The only change is L1's/X4's learning-rate transform: the four `1e-4` literals of `fit_lora.py` (lines 103, 119, 162, 203) become the name `LR`. Rebound, as in X4:
- `HERE` → this package;
- `execution_guard` → the X5 policy;
- `require_release` → the X5 fit release;
- `identity` gets `_lr<tag>` appended;
- `source_hashes` additionally covers the X5 files.

**2 GPUs per fit, as in the paper.** `fit_lora.py` asserts `WORLD_SIZE == 2` and shards microbatches by rank. A 1-GPU variant would need a code change, so X5 does not use one.

**Dev split** (`build_dev_split.py`, fixed before any output, X4's layout).
- **Source:** 128 prompts from each target's E2 training pool, excluding by group ID **and** by rendered messages:
  - training subsets 43 and 44;
  - the 128 Table-2 test prompts;
  - the evaluator's warmup file (`qwen8b_data/<d>_train.json`, the original 8B training cohort);
  - the qualification gate IDs.
- **Selection:** `Random(20261109)`.
- **Layout:** interleaved dev/reserve, so `--workers 2 --worker 0` evaluates exactly the 64 dev prompts. The reserve is never evaluated.

**Evaluation.** The paper's canonical evaluator `evaluate.py --size 8b --domain <d> --method mapped`, through `x5_eval.py`:
- greedy, BF16, SDPA, cap **2,048** (the cap of the paper's 8B Table 2 contracts), timing pass 0;
- `--workers 2 --worker 0` on the dev file;
- `case` = the canonical 8B case with `eval` = the X5 dev file and `x5_split = 'dev'`.

Reference cells (context only, not part of any prediction): one native (unadapted-drafter) dev run per target.

**Metric.** Dev τ, the paper's `aggregate.metrics` `average_acceptance`: pooled accepted tokens / verification steps over the 64 dev prompts.

**Reported.**
- every cell;
- the best LR per kind and target;
- the geometric mean over the two targets, and its best LR per kind;
- a parabola in log10(LR) through the best grid point and its two neighbours, giving the fitted optimum (as for X3). If the best point is at a grid edge, it is reported as an edge and not extrapolated.
- the comparison with 4B DFlash (geometric-mean dev τ over the same grid):
  - maps 6.64 / 7.06 / 6.99 / 6.44 / 6.14, fitted optimum 1.45e-4;
  - direct 5.78 / 6.14 / 6.62 / 7.09 / 7.04, fitted optimum 1.54e-3.

## 3. Predictions (copied from the plan's X5 row; fixed now)

1. **Maps:** the best LR (geometric mean over the two 8B targets) is **1e-4**, with a fitted optimum ≈ **1.5e-4**.
2. **Direct update:** the best LR is **1e-3 or 3e-3**. The reasoning is a gain argument:
   - the 8B DFlash fusion gains are 16.6 / 11.8 / 13.7 / 10.6 / 5.3, mean 11.6, all blocks full rank 4,096 (computed from `z-lab/Qwen3-8B-DFlash-b16` @9b41424b);
   - that mean is ≈ 1.2× the 4B DFlash mean of 9.4;
   - so the direct optimum is ≈ 1.2 × 1.54e-3 ≈ **1.9e-3**.

**What this is.** X5 is a **replication** of the 4B DFlash pattern on a second model size of the same drafter family. The gain ratio of 1.2 is too close to 1 to test the scaling law, so X5 is not a new scaling test.

**Risk.** CodeAlpaca has little headroom: the paper's 8B CodeAlpaca speedup is only 1.05×. Its curve may be flat, and the geometric mean would then be dominated by math. Every cell is reported either way.

## 4. Gates (node09; GPU cap)

**GPU cap: 6 concurrent GPUs for all of our jobs.** L1 A5 (`l1-a5test_*`, node08, 1 GPU each) holds at most 2 GPUs at once:
- math and kicad until about 21:30;
- nanocoder after math, until about 22:25;
- kicad until about 01:15.

X5 runs only on node09, in lanes chained with `--dependency=afterany`, so it never holds more than **4** GPUs at once: 4 + 2 ≤ 6. A stage is submitted only after the previous stage's audit, so stages never overlap. CPUs and memory per job are modest (6 CPUs / 64 GB per GPU) because of the account's CPU quota (AssocGrpCpuLimit).

**Procedure for every gate.**
1. Set the flag only after the previous audit passes, and log it in the policy `note`.
2. Rebuild the bundle with `build_code_bundle.py --package rebuttal/runs/x5_qwen8b_lr_20261109`. The builder gains one tree, `experiments/dflash_qwen8b_20260913` (depth 1, `.py`), for the paper's 8B model, objective and common. The E9 package is not bundled because it is 748 MB. X5 instead carries a verbatim copy of E9's `EIGHT_B`, `PINNED_TYPES` and `fetch()` in `x5_stage.py`, plus byte copies of E9's two `local_meta/.../download_manifest.json`. `test_cpu.py` T7 checks both against E9's source.
3. Upload the bundle with a sha256 check.
4. Submit. Jobs extract the bundle to `/tmp/yashas.kotre/spec_decode` under the shared flock and check `required_files.sha256`.

| Gate | Flag | Jobs | Audit → releases |
|---|---|---|---|
| G0 stage | `x5_stage_authorized` | login: `x5_stage.py --login` (download + SHA-256); node09 CPU job `x5_stage.py --node` (copy, re-hash, exact file sets, 8B target/drafter vs `expected_model_hashes.json`) | receipt `validation/stage_receipt.json` |
| G1 S1 preflight | `x5_s1_preflight_authorized` | 2 × 1 GPU: collector `--preflight` generate + capture per target (4 prompts, caps 1/64/256/4096) | `x5_audit.py --stage s1_preflight`: contract digest = folder key; scope/case/selected/missing_ids (= sorted 4,096 subset-43 IDs)/artifacts/code; 4 consistent rollouts; 3 finite BF16 tensors [len, 20,480] → `collection_8b_<d>_<key>_release.json` |
| G2 S1 | `x5_s1_authorized` | 2 × 1 GPU: generate → capture → bind (subset 43) per target | `--stage s1`: 4,096 rollouts under the released key; capture complete; manifest digest, 4,096 items, lengths; finish reasons reported |
| G3 fit preflight | `x5_fit_preflight_authorized` | 2 bounded fits (math, both kinds @1e-3, 2 updates), 1 lane × 2 GPUs | `--stage fit_preflight` → 20 fit releases (X5 package hashes) |
| G4 fits | `x5_fit_authorized` | 20 fits, 2 lanes × 2 GPUs | `--stage fit`: complete, 512 updates, finite losses, recipe LR = arm LR, 83,886,080 parameters, export present → eval releases (export sha256) |
| G5 dev | `x5_eval_dev_authorized` | 20 mapped + 2 native dev evaluations, 4 lanes × 1 GPU | `--stage results` → `results/X5_TABLE.md` + `results/x5_results.json` |

**Cost (estimates; actuals reported).** E2's 8B fits trained in 265 s / 261 s on 2 GPUs.

| Stage | Estimate |
|---|---|
| Fits | 20 × ≈ 7 min × 2 GPUs ≈ 4.7 GPU-h |
| S1 | ≈ 2 × (generation 0.5 h + capture 0.5 h) ≈ 2 GPU-h |
| Dev | 22 × ≈ 6 min ≈ 2.2 GPU-h |
| Preflights | ≈ 0.5 GPU-h |
| **Total** | **≈ 9.5 GPU-h**, wall ≈ 4 h on node09's 4 GPUs |

## Amendment A1 (2026-11-09 21:40, GPU cap; scheduling only; before any fit or evaluation output)

**Change.** At 21:35 the lead lowered the cap. Another package (E2a timing passes, job names `e2a*`) is guaranteed 2 GPUs, so the X5 cap is now 6 − (running L1 A5 jobs) − 2:
- 2 GPUs while A5 holds 2;
- 3 after A5 nanocoder (62454) ends;
- 4 after A5 kicad (62452) ends.

**Scheduling under the new cap.**
- **S1:** 2 × 1 GPU, unchanged.
- **Fits:** one 2-GPU lane of 20, instead of two lanes.
- **Dev evaluations:** each cell is released as soon as its fit passes the fit audit (`x5_audit.py --stage fit`; the audit releases only passing cells, as in X3). They are submitted in 1-GPU lanes (`make_jobs.py --stage dev_<tag> --cells … --lane-deps …`). A lane that would exceed the cap starts only after the A5 job that frees its GPU, via `--dependency=afterany:<A5 job>`, or after the last fit.
- `jobs/dev/` (the original 4-lane render) and `jobs/dev_test/` (a render check) are unused.

The design, data, metric and predictions are unchanged.

## Execution log and outcome (2026-11-10 00:20; numbers are in `results/X5_TABLE.md` and `results/x5_results.json`)

**Gates.**

| Gate | Jobs | Outcome |
|---|---|---|
| G0 | login download + 62468 | passed |
| G1 | 62470 / 62471 | passed |
| G2 S1 | 62476 / 62477 | passed; math 15.6 min, CodeAlpaca 26.9 min |
| G3 | 62504 / 62505 | passed |
| G4 fits | 62511–62530 | 20/20 passed |
| G5 dev | 22 jobs | all completed |

**Audits.** S1 manifests are math `c7c5e4c6…` and CodeAlpaca `2d1e75d0…`, with 4,096 items each.

**Saved copies.** `node_copy/` holds read-only copies of the node outputs used by the audits:
- the evaluations, fit summaries, export sha256 and manifests;
- the S1 contracts and capture summaries.

Rollouts and features stay on node09 scratch.

**GPU-hours (sacct).** 4.74 GPU-h in total:

| Stage | GPU-h |
|---|---:|
| S1 preflight | 0.10 |
| S1 | 0.71 |
| Fit preflight | 0.04 |
| Fits | 3.27 |
| Dev | 0.63 |

**Predictions** (§3; the geometric mean over the 2 targets).
- **Best grid LR:** held for both kinds. Maps peaked at 1e-4 and the direct update at 1e-3.
- **Fitted optima:** both came out below the predicted values (maps ≈ 1.5e-4, direct ≈ 1.9e-3). The ratio of the direct optimum to the maps optimum is about 10×, as at 4B. `results/X5_TABLE.md` gives the values.
- **CodeAlpaca:** the maps' best is at the lower grid edge (3e-5). No optimum is extrapolated for it.
