# L4/L5: data efficiency and off-task robustness of maps vs. drafter LoRA. Pre-registered 2026-11-07, prepared and not launched

Plan items **L4** and **L5** ([`../../plan.md`](../../plan.md) §3.3). Both build on L1
([`../l1_lora_sweep_20261107`](../l1_lora_sweep_20261107/README.md)). They reuse L1's S1 data, its fit wrapper, its
evaluation contract, its dev-selected learning rates and its final checkpoints, so every L4/L5 number is directly
comparable to an L1 number.

| Reviewer × point | Question | Item |
|---|---|---|
| **aBh8 W1** (weak reject): "LoRA-tuning the drafter is the comparison that matters … the frozen drafter property does not buy much" | With few target trajectories (16, 128, 512, 2,048), which adapts better: the five per-stream maps or a rank-128 drafter-body LoRA, each at its own L1-selected LR? | L4 |
| aBh8 W1 ("frozen drafter does not buy much") | For a LoRA target, does rewriting the drafter backbone (body LoRA) degrade drafting on the target's *other* workloads more than re-mapping its inputs (maps)? | L5 |

Nothing has been submitted. Turing was used read-only (`squeue`, `sacct`). Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. No file outside this folder was created or changed; L1's
files are imported from L1's folder and are never modified (`sys.dont_write_bytecode` is set before any L1 import).
The design below was fixed before any L4/L5 output existed. After the first job is submitted, §2 may not change;
any later change goes in a dated amendment section with its reason.

## 1. What the paper and L1 already fix

**Figure 3 (left panel), the paper's small-data points.** `ICLR_v2/build_figures.py` plots the `smalllora` rows of
`ICLR_v2/audit/table_data.json`, which come from [`small_scaling.md`](../../../small_scaling.md) via
`build_evidence.py`, joined with the `scalinglora` maps rows from 4,096 examples upward. The runs are in
`experiments/dflash_small_scaling_20260916`. Their rule, verified here (test_cpu.py T3, verify_contracts.py S3):

- **Data.** The N-example manifest is the **first N items** of the 4,096-example manifest, in its stored order.
  `p1/setup/<d>_<N>.json` for N = 16/128/512/1,024/2,048 are exact prefixes of the seed-42 scaling manifests.
  `prepare_512.py` writes `items[:N]` with presentations = unique_examples = N.
- **Updates.** `worker.sh` runs `p1/train.py --kind maps_full --epochs 1 --max-steps $((n/8))`. That is one epoch,
  global batch 8, and **N/8 updates** (2/16/64/256 for N = 16/128/512/2,048).
- **Schedule.** The relative schedule is kept: 5% linear warmup, then cosine to 0 over N/8 updates. At N = 16 this
  gives update 2 a learning rate of 0, and the paper keeps that behaviour.
- **Other settings.** LR 1e-4 for every N, seed 42, final checkpoint, AUF with 32 anchors.

**L1** (running) fixes the following. Its learning-rate parameterization is an AST transformation of the unchanged
`fit_lora.py`: the four `1e-4` literals become `LR`, the `--kind` choices become `KINDS`, and the code is identical at 1e-4.

| What L1 fixes | Where (node08, root `/tmp/yashas.kotre/spec_decode`) |
|---|---|
| S1 subset-43 manifests, E2 item order, 4,096 items | `rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_<d>_subset43.json`. Contracts are in L1 `validation/s1_receipt.json`: math `212d446f…`, KiCad `f670d143…`, NanoCoder `30401cd2…` |
| S1 features (read-only) | `rebuttal/runs/l1_lora_sweep_20261107/s1/capture/4b_<d>/<contract>/features/*_target.pt` |
| PCA bases (O1 `maps_r128` only) | `…/l1_lora_sweep_20261107/s1/pca_root/setup/<d>_pca.pt`; audited hashes are in L1 `validation/pca_sha256.json` |
| Selected LR per (arm, target) | L1 `selection.json` (local, written by L1 `select_lr.py` at L1 gate G7) |
| Final checkpoints at the selected LR | `…/l1_lora_sweep_20261107/fits/4b_<d>_subset{43,44}_<kind>_lr<sel>/export/model.safetensors`. Subset 43 is the sweep fit; subset 44 is the final fit |
| Export SHA-256 of those checkpoints | L1 `validation/test_plan.json`, written by L1 `audit_evals.py --stage test` at G8 from L1's independent export audit |
| Same-campaign unadapted ("native") passes and test cells | L1 `evaluations/<key>/part0.json`; keys are in L1 `validation/test_plan.json` |
| Evaluation contract (128 Table-2 prompts, cap 2,048, greedy, BF16 SDPA, seed 0, node08) | L1 `validation/eval_templates.json` (audited at G5) |

For LoRA targets, the evaluator's `--method native` is the released DFlash drafter for base Qwen3-4B, with the target
LoRA merged into the target model. That is the **unadapted** drafter, the paper's ×unadapted denominator. No other
"native" drafter exists for a LoRA target.

## 2. Pre-registered design

### 2.1 L4 arms and data

- **Primary pair:**
  - `maps_full`: five identity-initialized per-stream maps, 32,768,000 parameters.
  - `body_r128`: drafter-body LoRA with rank 128 and alpha 256 on q/k/v/o/gate/up/down in all 5 layers, 36,700,160 parameters.

  Both are built by the paper's code through L1's wrapper.
- **Optional pair O1** (equal parameters, the L2 sizes): `maps_r128` (3,276,800) vs `body_r11` (3,153,920).
  - O1 runs only if the lead sets `o1_authorized` before any L4 **test** output exists. The decision is recorded in an amendment here.
  - Cost: +5.4 GPU-h.
- **Training-set sizes:** N ∈ {16, 128, 512, 2,048} = the first N items of L1's subset-43 manifest
  ([`build_manifests.py`](build_manifests.py) → `manifests/4b_<d>_subset43_n<N>.json`, nested; contracts in
  `data/manifest_index.json`).
  - The **N = 4,096 point is L1's own subset-43 fit** at the same selected LR, so no new fit is made for it.
  - E2's item order is a seeded random sample (`prepare_prompt_pools.select`, `random.Random(43)`), so each prefix
    is a random subset. Mean lengths of the 16/128/512/2,048/4,096 prefixes:
    - GSM8K: 249/225/222/228/226
    - KiCad: 3,832/3,607/3,600/3,618/3,629
    - NanoCoder: 300/327/302/305/298
- **Targets:** GSM8K, KiCad and NanoCoder (Qwen3-4B LoRA targets), seed 42, one subset (43), as in Figure 3.
- **Fits:** 24, or 48 with O1.

### 2.2 L4 recipe (fixed)

The recipe is L1's, which is the paper's E2 placement recipe (`fit_lora.py` unchanged), plus the paper's small-data rule:

- AUF, 32 anchors, 1 epoch over the N examples, global batch 8 (2 GPUs × microbatch 2 × accumulation 2);
- **N/8 updates**;
- AdamW with weight decay 0, 5% warmup then cosine over N/8 updates, clipping 1;
- seed 42 for initialization, shuffle and anchors; final checkpoint; the paper's `export()`.

**Learning rate:** each arm's **L1 dev-selected LR for that target** (`selection.json`), the same for every N. The paper
also used one LR for all N.

Only N and the arm vary. The update rule follows N, exactly as in Figure 3. As `small_scaling.md` says, more examples
also means more updates; this is not a fixed-compute comparison.

### 2.3 L4 evaluation and metric

- **Evaluator:** the canonical one (`paper_expansion_20260919/evaluate.py`) with L1's test contract: the target's
  128 Table-2 prompts, cap 2,048, greedy, BF16 SDPA, seed 0, node08.
- **Timing:** one timing pass (pass 0) per L4 checkpoint, for both arms.
- **Metric:** ×unadapted(arm, target, N) = mean request TPS ÷ L1's same-campaign unadapted mean (3 passes, L1 test).
  - The N = 4,096 point uses L1's subset-43 test cell, pass 0. L1's 3-pass value for `maps_full` is shown beside it.
- **Also reported:**
  - τ (pooled acceptance) and cap hits;
  - maps − LoRA at every (target, N);
  - the fraction of the 4,096-example gain reached, (x(N) − 1)/(x(4096) − 1);
  - the harmonic mean over the three targets at every N.
- **Drift check:** one unadapted pass per target in the L4 campaign, reported as a ratio to L1's unadapted. It is not used as the denominator.
- **Pre-registered reading:**
  - A (target, N) cell is "maps better" if maps − LoRA > 0.02, "LoRA better" if it is < −0.02, and a tie otherwise.
  - The band is L1's tie band, which reflects one-pass timing noise of 1–3%.
  - Every cell is reported.

### 2.4 L5 cells, arms, passes and metric

- **Cells:** for each target LoRA t ∈ {GSM8K, KiCad, NanoCoder}, the other two targets' 128 Table-2 prompt files.
  That gives 6 off-task cells.
  - **The target's own LoRA stays active.** Its adapter, tokenizer, chat template, warmup prompts and the unadapted
    drafter are those of the canonical case for t.
  - Only the prompt file changes: `case.eval` is swapped and a `case.l5_workload` marker is added
    ([`l45_eval.py`](l45_eval.py), the `e2a_eval.py` pattern).
- **Feasibility.** The canonical case resolution (`resolve_case`, `--domain`) cannot select another domain's prompts.
  The wrapper therefore swaps only the eval file.
  - The prompt files store chat messages, which `evaluate.py` renders with the target's own tokenizer.
  - [`render_offtask.py`](render_offtask.py) shows that **all 6 off-task renderings are token-identical (128/128) to
    the workload's own paper Table-2 inputs** (and on-task 3/3).
  - Local tokenizer files are SHA-256-equal to the evaluation contracts. The base Qwen3 template and the NanoCoder
    template render these prompts identically.
  - So in an L5 cell, the only differences from the workload's own Table-2 evaluation are the target LoRA and the drafter.
- **Arms per cell:**
  - **Unadapted** drafter, timing passes 0/1/2.
  - **`maps_full`** L1 checkpoints at the selected LR for target t, subsets 43 and 44, pass 0 each.
  - **`body_r128`** L1 checkpoints at the selected LR for target t, subsets 43 and 44, pass 0 each.

  That is 7 runs per cell and **42 runs** in total.
- **Metric:** ×unadapted(arm, cell) = mean over the arm's two checkpoints of TPS ÷ mean unadapted TPS over 3 passes on
  the same (t, workload). The τ ratio is computed the same way.
  - On-task diagonal: L1's test cells with the same definition (pass 0 per checkpoint; L1's own 3-pass `maps_full` value is shown too).
  - Per-subset values are always shown.
- **Pre-registered reading:**
  - An arm "degrades off-task" in a cell if its ×unadapted < 0.98. A cell is "maps better" if maps − LoRA > 0.02,
    "LoRA better" if it is < −0.02, and a tie otherwise.
  - Summary per arm: the harmonic mean over the 6 off-task cells, the number of cells below 0.98 and above 1.02, and the on-task harmonic mean.
  - Every L5 row's prompt tokens must equal the workload's paper inputs. The aggregate asserts this.
  - Output identity with the unadapted run is reported. Greedy speculative decoding is lossless up to BF16 numerics,
    so TPS differences reflect acceptance.
- **Hypothesis direction** (from aBh8 W1), stated before any output: if the frozen backbone helps off-task, `maps_full`
  should stay closer to 1.0 off-task than `body_r128`. The result is reported whichever way it comes out.

### 2.5 Reporting

- Every run is reported, including failures.
- Diverged fits are not retried and are recorded as such.
- Infrastructure failures (node fault, preemption, TIMEOUT) are resumed with the identical contract: from `resume.pt`
  for fits, and from the per-prompt result rows for evaluations.
- A kind with no L1-selected LR for a target (all four LRs diverged in L1) has no L4/L5 cell for that target, and the
  cell is reported as "no selected configuration".

## 3. Code reuse

All reused code is unchanged. Every wrapper checks its pins and refuses on a mismatch.

| Reused file | SHA-256 | Used by |
|---|---|---|
| `experiments/paper_expansion_20260919/fit_lora.py` | `ffda0371…` (= every E2 fit) | `l4_fit.py`, through L1's transformation plus one more (below) |
| `…/paper_expansion_20260919/evaluate.py`, `common.py` | `ddc05c57…`, `65187d9d…` (= every 4B Table 2/21 contract) | `l45_eval.py` (runs its own `main()`) |
| `…/paper_expansion_20260919/aggregate.py` | `69a00fc2…` | `aggregate.py` (`metrics`) |
| `experiments/dflash_auf32_20260912/{model,objectives,common}.py`, `dflash_five_ba32_20260912/*`, SpecForge, upstream DFlash | L1 `pinned.py` (verified by `pinned.verify('fit')`) | fits |
| L1 `l1_fit.py` | `717e9544…` | `l4_fit.py`: `transformed_tree()`, `install()`, `KINDS`, `FIT_LORA` |
| L1 `common_l1.py`, `pinned.py` | `993ecaee…`, `bd71442b…` | imported by `l1_fit.py` |
| L1 `export_index.py` | `534b3998…` (A2; was `b8f8e62f…`) | `l4_export_index.py` (`compare()`, the FP64 export equations) |
| L1 `audit_fits.py` | `74b08418…` | `audit_fits.py` (`implementation()`, `paper_pins()`, `contract()`; local only) |
| L1 `validation/eval_templates.json`, `pca_sha256.json` | `9b958de5…`, `9e0a5700…` | the evaluation-contract prediction (local); PCA record |
| Small-data references (read, not run): `dflash_small_scaling_20260916/p1/train.py`, `worker.sh`, `prepare_512.py` | `f62db34b…`, `b4eb5465…`, `c08e5713…` | `verify_contracts.py` S3, `test_cpu.py` T3 |

L1 pins are in `common_l45.L1_CODE`/`L1_LOCAL_ONLY`. They are checked locally (`verify_l1()`) and on node08 by
`node_check.py`, under the extraction lock with retries. If L1 amends one of these files, L4/L5 refuse until the pins are
updated in a dated amendment.

**How the recipe stays the paper's/L1's** ([`verify_contracts.py`](verify_contracts.py); output in `audit/static_contract_diff.txt`):

- **`fit_lora.py`: L1's transformation unchanged, plus one more.**
  - The int literal `512` at line 140 (update count) and the three at line 162 (warmup+cosine length) become `STEPS = N/8`.
  - The `4096` at line 94 (`presentations` assertion) and line 203 (summary `examples`) become `EXAMPLES = N`.
  - The `4096` at lines 90 and 147 (response cap) are untouched.
  - Back-substitution yields L1's tree exactly (S1). With LR = 1e-4 as well, it yields the paper's `fit_lora.py`.
    **At N = 4,096 the compiled code is L1's code.**
- **The update rule is the paper's small-data rule.** For N ∈ {16, 128, 512, 2,048, 4,096} and every update k, the
  compiled schedule gives exactly the same learning rate as `p1/train.py` run by `worker.sh` (S3).
  - The unchanged `batches()` yields N/4 microbatches per rank, that is N/8 updates, and visits every manifest item once.
  - The small-data study's trainer differs from `fit_lora.py` only in packaging. It uses the same model code
    (`p1/model.py` = auf32 `model.py` at 32 anchors), the same objective file, the same chunk/pair/rank batching, the
    same anchor seeds (`42·1000 + rank·3000 + microbatch`), AdamW and clipping.
  - Its separate `fc.bias` LR group never applies: neither arm has a bias.
- **Rebinding.** `l1_fit.install()` performs L1's rebinding. `l4_fit.py` then rebinds:
  - `HERE` → this package;
  - `execution_guard` → this package's policy;
  - `source_hashes` → L1's map + `l45/l4_fit.py` and `l45/common_l45.py`;
  - `identity` → `…_lr<tag>_n<N>`.

  The prefix manifest is re-checked on node08 against L1's audited manifest on every rank.
- **Evaluation.** `evaluate.py` runs through its own `main()`. The rebound names are `resolve_case` (off-task: `eval` +
  `l5_workload` only), `HERE`, `execution_guard` and `source_hashes`.

**Expected contract diff.**

- **Fit vs L1:** a fit's contract differs from L1's contract for the same target, kind and LR only in `manifest` and
  `implementation.l45/*`.
- **Fit vs paper:** differs from the paper's subset-43 contract of the same kind only in `manifest`, `lr`,
  `implementation.l1/*` / `l45/*` and the 5 never-imported auxiliary scripts.
- **Evaluation vs paper:** an evaluation contract differs from the paper's 4B contract of the same target/method only in
  `checkpoint_sha`, `timing_pass` and `code.l45/l45_eval.py`. Off-task cells also differ in `case.eval`,
  `case.l5_workload` and `eval_sha`.

  Artifact hashes (target, draft, adapter, tokenizer), warmup, cap, sampler, timer, versions and evaluator code are
  identical. Before staging releases, the preflight audit also requires each contract to equal the prediction derived
  from L1's audited templates.

## 4. Deviations (none changes a recipe, prompt, renderer or evaluator)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | L4 trains with the E2/L1 trainer (`fit_lora.py` via `l1_fit`), not the small-data study's trainer (`p1/train.py`) | L4 must be comparable to L1, whose 4,096 point is the curve's end | Same model, objective, batching, seeds and schedule (S3 proves the LR sequence is identical). Only the packaging differs |
| D2 | Data = L1's regenerated E2 subset-43 cohort, not Figure 3's seed-42 scaling cohort | Those rollouts and features were purged; L1 regenerated E2's (S1) | Prefix rule identical. The L4 curve is not an overlay of Figure 3 |
| D3 | Cap 2,048 for all targets with the canonical evaluator (L1 contract) | Figure 3's small points used the older `benchmark.py` with KiCad at cap 8,192 | KiCad ×unadapted is not numerically comparable to Figure 3. It is comparable to Table 21 and L1 |
| D4 | LR = each arm's L1 dev-selected LR for every N (the paper used 1e-4 for every N) | Each method gets its own tuned LR (aBh8 W1, plan ground rule 3). One LR per arm across N, as in the paper | The LR is tuned at 512 updates and may not be optimal at 2–64 updates. This holds for both arms; stated as a limitation |
| D5 | One timing pass per checkpoint for both arms (the placement-table convention is 3 for `maps_full`) | Equal treatment of the two arms; budget | One-pass noise is 1–3%, covered by the ±0.02 band. L5 uses two checkpoints per arm |
| D6 | L4 uses one subset (43) and one seed | As in Figure 3; budget | No across-subset spread for L4 (L5 has two subsets) |
| D7 | L5 keeps the target's own warmup prompts while the measured prompts are swapped | The canonical case binds warmup to the target; it is 2 untimed 64-token prompts that only warm kernels | None on timed rows |
| D8 | L5 reuses L1's checkpoints; no new fit | They are the L1-selected configurations the question is about | L5 inherits L1's deviations (S1 data, PCA D2 for `maps_r128`, not used here) |

## 5. Picking up L1's selected LRs and checkpoints

1. **After L1 gate G7.** L1's `select_lr.py` writes `rebuttal/runs/l1_lora_sweep_20261107/selection.json` locally.
   Run `python3 -B bind_l1.py --stage lr`.
   - It copies `chosen[kind][target]` for `maps_full`, `body_r128`, `maps_r128` and `body_r11` into `validation/l1_binding.json`.
   - It records the SHA-256 of L1's `selection.json` and refuses later if that file changes.
   - The LR enters each L4 fit's command line and contract (`lr`). The fit releases are staged only for those LRs
     (`audit_fits.py --stage release`).
2. **After L1 gate G8** (27 subset-44 final fits, export audits, then L1's `audit_evals.py --stage test`, which writes
   L1 `validation/test_plan.json`). Run `python3 -B bind_l1.py --stage checkpoints`. For each target it binds:
   - the `maps_full` and `body_r128` runs `4b_<t>_subset{43,44}_<kind>_lr<sel>`;
   - their node08 paths `/tmp/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/fits/<run>/export/model.safetensors`
     (read-only from the login node as `/scratch/node08/yashas.kotre/spec_decode/…`);
   - their export SHA-256 from L1's independent export audit;
   - L1's test keys (N = 4,096 endpoint, on-task diagonal, unadapted denominators).

   `audit_evals.py --stage l5` puts those SHA-256 into the L5 release contracts. `evaluate.py` hashes the file at run
   time, so a different file cannot run.

L4 needs only step 1. L5 needs step 2. The aggregate needs L1's G9 test outputs: a read-only L1 node copy of
`evaluations/`.

## 6. Runbook (ordered; each gate must pass before the next submission)

Each GPU stage has its own policy flag. The user sets it only after the previous gate.

**G0: local preparation (done).**

- `python3 -B build_manifests.py <L1 manifests copy>` → MANIFESTS_OK.
- `python3 -B render_offtask.py` → RENDERING_IDENTICAL.
- `python3 -B test_cpu.py` → 8/8 tests pass (`audit/cpu_tests.json`).
- `python3 -B verify_contracts.py` → static part identical.
- `python3 -B check_bundle.py --out <tmp>` → BUNDLE COMPLETE: 1,973 members, 100 MiB.

  The bundle alone passes the builder's own import check. In a node simulation (L1 bundle + this bundle), every
  wrapper compiles for every N.
- An end-to-end dry run of every CPU tool on synthetic outputs ran in an isolated scratch root (binding → audits →
  releases → jobs → aggregate). Negative tests: a changed warmup hash, and a 512-step schedule logged by an
  N = 2,048 preflight, are both rejected.

**Before G1:**

1. Reserve GPU-hours in `turing_budget.json`.
2. Build and copy the bundle. Use **this package only**, so the bundle never carries L1 files and can never overwrite
   L1's newer files on the node. **No `TREES` additions are needed.**
   ```
   python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l45_maps_vs_lora_20261107
   scp rebuttal/runs/node_stage_20261106/dist/code_bundle.tar turing:~/spec_decode/rebuttal/l45_code_bundle.tar
   ```
   Copy right after building, because `dist/` is shared by all packages. Repeat after **every** gate, because the
   releases live in `validation/`.
3. Copy `jobs/` to `~/spec_decode/rebuttal/l45/` on Turing.
4. Every job extracts the bundle under `flock`, requires L1's staging receipt, and runs `node_check.py` under the same
   lock, with retries.

**G1: preflights.** These need only what is on node08 now: L1's S1 data and L1's audited fit-preflight exports. They
can run as soon as GPUs are free.

1. Set `fit_preflight_authorized`. Run `bash jobs/submit_fit_preflight.sh`: 9 two-update fits at LR 1e-3; 0.15 GPU-h.
   - The fits cover every (target, primary kind) at N = 2,048, plus GSM8K `maps_full` at N = 16/128/512.
2. Set `eval_preflight_authorized`. Run `AFTER=<last fit-preflight job> bash jobs/submit_eval_preflight.sh`: 18 bounded
   runs; 0.35 GPU-h.
   - The runs are native + mapped for the 3 on-task and 6 off-task cells. The mapped runs use L1's `maps_full` LR-1e-3
     preflight export of the target.
3. Fetch a node copy (below), then run:
   - `audit_fits.py --stage preflight <copy>`;
   - `audit_evals.py --stage preflight <copy>`;
   - `verify_contracts.py <copy>`.

   **Gate:** every check passes (§3). This includes the logged learning rates of updates 1 and 2, which must equal the
   schedule over N/8 updates, and the prompt tokens, which must equal the workload's paper inputs. The audit writes
   `validation/eval_templates.json` and the L5 time limits.

**G2: L4 fits (after L1 G7).**

1. `bind_l1.py --stage lr`.
2. Decide O1 and record it here.
3. `audit_fits.py --stage release [--o1]`.
4. `make_jobs.py --stage l4_fit [--o1]`.
5. Rebuild and copy the bundle. Set `fit_authorized` (and `o1_authorized`). Run `submit_l4_fit.sh`: 24 fits in
   2 lanes of 2 GPUs, + 3 CPU export audits; 0.83 GPU-h; ≈ 0.25 h wall.
6. Fetch, then:
   - `audit_fits.py --stage check <copy>`;
   - `audit_evals.py --stage l4 <copy> [--o1]`, which reads `fits_index/` and writes `validation/l4_eval_plan.json` and the releases;
   - `make_jobs.py --stage l4_eval [--o1]`.

**G3: L4 evaluations.** Rebuild and copy the bundle. Set `eval_l4_authorized`. Run `submit_l4_eval.sh`: 24 mapped runs
+ 3 unadapted drift checks, in 4 lanes; 5.1 GPU-h; ≈ 1.3 h wall.

**G4: L5 (after L1 G8).**

1. `bind_l1.py --stage checkpoints`.
2. `audit_evals.py --stage l5`, which writes `validation/l5_eval_plan.json` and the releases.
3. `make_jobs.py --stage l5_eval`.
4. Rebuild and copy the bundle. Set `eval_l5_authorized`. Run `submit_l5_eval.sh`: 42 runs in 4 lanes; ≈ 8 GPU-h; ≈ 2 h wall.

G3 and G4 are independent. Either can go first, subject to the 4-GPU cap.

**G5: aggregate (after L1 G9 and all L4/L5 runs).** Fetch this package and L1's `evaluations/`, then run:

- `python3 -B aggregate.py <copy> <L1 copy>` → `results.md`, `results.json`;
- `python3 -B verify_contracts.py <copy>`.

After G5, update `plan.md` §3.3/§9, `tracker.md`, `directory_structure.md` and `experiment_logs/` (repo policy). This
package does not edit them.

**Fetching a node copy** (read-only; run from the laptop):
```
R=yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l45_maps_vs_lora_20261107/
rsync -a --exclude 'model.safetensors' --exclude 'resume.pt' "$R" <copy>/
```

**Concurrency.** All of `submit_*.sh` use dependency lanes, so a stage never holds more than 4 GPUs. 2-GPU fits run in
2 lanes; 1-GPU evaluations run in 4. Because L1 (and E3) share the 4-GPU cap, submit with `AFTER=<jobid>` set to the
last job of the work that holds the GPUs. Check `squeue -u yashas.kotre` first.

## 7. GPU-hour estimate

Unit costs:

- **Fits** (sacct of L1, 2026-11-07): KiCad `body_r128` at 4,096 = 5:26 and `body_r256` = 5:45–6:42. Preflights take 0:21–0:27.
- **E2 fits:** math/NanoCoder ≈ 3.5 min. This gives 0.4 min start-up + 0.00075 (math/NanoCoder) or 0.0013 (KiCad) min per example.
- **Evaluations:** generation seconds of the paper's own 128-prompt records + 1.2 min load:
  - math: native 154 s, mapped 112–154 s;
  - NanoCoder: 167–276 s;
  - KiCad: mapped 828–1,292 s, native 1,743 s (111/128 cap hits);
  - L1 evaluation preflights: 26–50 s.
- **KiCad L4 estimates by N:** 30, 27, 24, 21 min for N = 16, 128, 512, 2,048. Small-N drafters run close to the unadapted speed.
- **L5 KiCad-workload runs:** 26 min central estimate. The range runs from 18 min (KiCad-adapted speed) to 32 min (KiCad-LoRA unadapted speed).

| Stage | Jobs | GPU-h (expected) | Time-limit envelope (GPU-h) | Study |
|---|---:|---:|---:|---|
| fit preflights | 9 | 0.15 | 3.0 | L4 |
| evaluation preflights | 18 | 0.35 | 4.5 | L4 0.11, L5 0.24 |
| L4 fits (+3 CPU export audits) | 27 | 0.83 | 12.0 | L4 |
| L4 evaluations (24 + 3 drift) | 27 | 5.14 | 15.0 | L4 |
| L5 evaluations | 42 | 8.05 (range 6.2–9.5) | 23.3 | L5 |
| **Total** | | **≈ 14.5**: L4 ≈ 6.2 (plan 7), L5 ≈ 8.3 (plan 7) | 57.8 | |
| Optional O1 (6 fit preflights, 24 fits, 24 evaluations) | +54 | +5.4 | +30 | L4 |

Time limits:

| Job | Limit | Expected |
|---|---|---|
| Fits | 15 min | ≤ 3.5 |
| Fit preflights | 10 min | |
| Evaluation preflights | 15 min | |
| GSM8K/NanoCoder-workload evaluations | 20 min | ~4 |
| KiCad-workload evaluations | 60 min | 21–32 |

An off-task cell gets 60 minutes if its preflight's longest prompt reached the 2,048 cap. Fits and evaluations are
resumable, so a TIMEOUT costs a resubmission, not a result. The L5 excess over the plan's 7 comes from the two
KiCad-workload cells: 14 runs at the 2,048 cap.

## 8. Risks

1. **The learning rate is tuned at 512 updates.** At 2–64 updates either arm may prefer a different LR. Both arms
   use their own L1-selected LR; the paper also used one LR across N. This is stated as a limitation (D4). No
   extra sweep is planned.
2. **N = 16 is effectively one update.** The paper's relative schedule gives update 2 a learning rate of 0. This is
   inherited unchanged and applies equally to both arms.
3. **Off-task generation lengths are unknown.** Examples: GSM8K/NanoCoder LoRAs on KiCad prompts, and the KiCad LoRA on
   GSM8K/NanoCoder prompts. The preflight records the longest prompt's length and sets that cell's limit; the cost
   range is in §7.
4. **L1 changes.** If L1 amends a pinned file, L4/L5 refuse until the pins are updated. If L1's `selection.json`
   changes after binding, `bind_l1.py` refuses.
5. **Bundle-extraction race.** A concurrent re-extraction of L1's bundle while `l4_fit.py` imports L1's files would
   crash the job (no wrong result); resubmit. Hash checks run under the lock.
6. **Greedy outputs.** Outputs should be identical across arms within a cell (lossless verification). BF16 numerics can
   change a few outputs; this is reported per run.
7. **4-GPU cap.** L1 (G7–G9) and E3 compete for the GPUs. Chain the stages with `AFTER=`.
8. **No stable L1 configuration.** If an arm has no stable L1 configuration for a target, the corresponding L4/L5 cells
   are reported as missing and are not substituted.

## Files

| Path | Role |
|---|---|
| `common_l45.py`, `execution_policy.json` | constants, arms, L1 pins, helpers (`load_l1` imports L1 modules under non-colliding names); policy (all false) |
| `build_manifests.py` → `manifests/`, `data/manifest_index.json` | the 12 nested prefix manifests |
| `render_offtask.py` → `data/offtask_rendering.json` | L5 prompt-identity evidence |
| `bind_l1.py` → `validation/l1_binding.json` | L1 LR and checkpoint binding |
| `l4_fit.py`, `l45_eval.py`, `l4_export_index.py`, `node_check.py` | fit and evaluation wrappers; FP64 export audit; node prerequisites |
| `make_jobs.py` → `jobs/<stage>/*.sbatch`, `jobs/submit_<stage>.sh`, `jobs/schedule_<stage>.json` | rendering only (preflight stages rendered; later stages need the binding/plans) |
| `audit_fits.py`, `audit_evals.py`, `verify_contracts.py`, `aggregate.py` | gates, releases, contract diff, results |
| `test_cpu.py`, `check_bundle.py`, `audit/cpu_tests.json`, `audit/static_contract_diff.txt` | CPU tests, bundle check |
| `package_sha256.txt` | SHA-256 of every package file at preparation time |

### Amendment A1 (2026-11-07, before any L4/L5 output exists)
- **O1 decided: YES.** `o1_authorized` is set to true: the equal-parameter pair `maps_r128` (3,276,800) vs `body_r11`
  (3,153,920) is added at every N (24 → 48 L4 fits; +≈5.4 GPU-h), because it is the matched-parameter comparison
  requested by the rebuttal plan (plan.md L2) for reviewer aBh8.
- The L5 estimate (≈8.3 GPU-h vs 7 planned) is accepted within the user-approved rebuttal budget.

### Amendment A2 (2026-11-07, before any L4 fit exists)
L1's independent export audit replaced its "each mismatch <= 1 BF16 ulp" rule with the deterministic FP32 forward-error
bound (L1 README Amendment A2: the 1-ulp rule rejects correct FP32 compositions at near-cancelling elements; 96 of L1's
108 sweep exports failed only that rule). `l4_export_index.py` imports L1's `compare()` unchanged, so it now passes the
same bound (computed from the same equations on absolute values), and `common_l45.L1_CODE` pins the amended
`export_index.py` (`534b3998…`). The 1%-mismatch limit, frozen-tensor and contract checks are unchanged.
Because `common_l45.py` enters every L4 fit contract (`audit_fits.implementation()`), the 15 fit preflights (58827–58841)
no longer reconstruct under the amended code. All 15 do reconstruct exactly with the pre-A2 `common_l45.py` hash
(`faa6fdb3…`, checked locally), and all 18 evaluation preflights pass `audit_evals.py --stage preflight` (evaluation
contracts do not include `common_l45.py`). So the 15 fit preflights are rerun unchanged on the amended bundle; a 1-CPU job
first renames the earlier `preflight/` to `preflight_v1_preA2/` (kept, not deleted), because `fit_lora.py` refuses an
existing summary with another contract. The evaluation preflights are not rerun.
