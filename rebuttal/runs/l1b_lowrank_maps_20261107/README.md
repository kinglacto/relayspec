# L1b: small maps that keep the identity, and the maps-vs-LoRA efficiency frontier. Pre-registered 2026-11-07, prepared and not launched

Plan item **L1b** ([`../../plan.md`](../../plan.md) §3.3, user request 2026-11-07). Builds on
[L1](../l1_lora_sweep_20261107/README.md) (stage 1 uses L1's protocol) and [L4/L5](../l45_maps_vs_lora_20261107/README.md)
(stage 2 uses L4's small-data protocol).

| Reviewer × point | Question | Stage |
|---|---|---|
| **aBh8 W1** (weak reject): "LoRA-tuning the drafter is the comparison that matters"; size/efficiency | Are maps competitive with drafter LoRA **at equal or smaller size** once they keep the identity? L1's rank-128 maps (`maps_r128`, 3.3 M) are a pure projection W_i = B_i A_i initialized at Q Qᵀ (top-128 PCA directions), discard most of each 2,560-d stream and score HM 1.081 | 1 |
| aBh8 W1 | What is the smallest (map size, number of training examples) at which maps reach drafter LoRA's full-data speedup? ("same speedup with X× fewer parameters and/or N× fewer examples") | 2 |
| aBh8 W1 | How do maps and LoRA compare **untuned**, at the paper's default LR 1e-4? | readout |

Nothing has been submitted. Turing was used read-only (`sacct`, `squeue`, `ls`, `sha256sum`, `cat`). Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. No file outside this folder was created or changed. L1's and
L45's files are imported from their own folders and are never modified; `sys.dont_write_bytecode` is set before any
import and every tool is run with `python3 -B`. The design below was fixed before any L1b output existed. After the first
job is submitted, §2 may not change; any later change goes in a dated amendment section with its reason.

## 1. Why, and what already exists

- **L1 result** (L1 `results.md`): `maps_full` HM 1.441, `body_r16` 1.444, `body_r64` 1.441, `body_r128` 1.464, but
  `maps_r128` only 1.081 (NanoCoder 0.753, i.e. slower than the unadapted drafter). `maps_r128` replaces each stream by
  its projection on 128 of 2,560 directions at step 0.
- **The paper's probe** (`ICLR_v2/sections/probes.tex`, "Low-rank corrections"): the *learned correction* W_i − I of the
  full maps is low-rank: keeping the identity and the best rank-256 approximation of W_i − I recovers 93–98% of the τ
  gain. So a map family that keeps the identity and learns a low-rank correction should be small and good.
- **Default LR (data that already exists, L1 `selection.json`, dev, x L1 dev native, 1e-4 vs selected):**
  `maps_full` GSM8K 1.393 / 1.393, KiCad 2.186 / 2.362, NanoCoder 1.121 / 1.121; `body_r128` 1.402 / 1.465,
  1.916 / 2.451, 1.145 / 1.137; `body_r64` 1.383 / 1.471, 1.893 / 2.447, 1.127 / 1.185; `body_r16` 1.346 / 1.423,
  1.631 / 2.311, 1.096 / 1.171. At the paper's LR the maps lead every LoRA rank on KiCad; tuning favours LoRA.
  The full table is printed by the aggregate (§2.7).

## 2. Pre-registered design

### 2.1 Stage-1 arms (the only new variables; everything else is L1's recipe)

| Arm (`--kind`) | Per-stream map | Init | Trainable params | ≈ LoRA size |
|---|---|---|---:|---|
| `mapsdelta_r180` | W_i = I + 2 B_i A_i | B_i = 0, A_i = PEFT default | 4,608,000 | `body_r16` 4,587,520 (+0.4%) |
| `mapsdelta_r384` | W_i = I + 2 B_i A_i | B_i = 0, A_i = PEFT default | 9,830,400 | ½ `body_r64` (9,175,040) |
| `mapsdelta_r768` | W_i = I + 2 B_i A_i | B_i = 0, A_i = PEFT default | 19,660,800 | ½ `body_r128` (18,350,080) ≈ `body_r64` |
| `maps_r384` | W_i = B_i A_i (the paper's rank-r map kind) | B_i = Q_i[:, :r], A_i = Q_iᵀ (PCA, as `maps_r128`) | 9,830,400 | ½ `body_r64` |
| `maps_r768` | W_i = B_i A_i | PCA, as `maps_r128` | 19,660,800 | ½ `body_r128` |

Parameters = 5 streams × (A: r × 2,560 + B: 2,560 × r) = 25,600 r (checked on the meta device and on the real build, T3/T4/T5).

**Correction maps `mapsdelta_r<r>`** ([`l1b_mapsdelta.py`](l1b_mapsdelta.py)), the paper's body-LoRA convention exactly:
- B_i ∈ R^{2560×r} = 0; A_i ∈ R^{r×2560} = PEFT 0.20's default LoRA A init (`nn.Linear(2560, r)`, `nn.Linear(r, 2560)`,
  `kaiming_uniform_(A, a=√5)`, `zeros_(B)`, cast to the base layer's BF16 and back to FP32 as the paper's `build()` does).
  T3 proves A_i is bit-identical to PEFT's `lora_A` from the same RNG state.
- lora_alpha = 2r, scaling s = alpha / r = 2.
- Forward per stream = PEFT's LoRA forward with the identity as base layer, then F_i:
  fc'(x) = Σ_i F_i (x_i + s B_i A_i x_i), summed in the paper `MapProjection`'s order.
- Merged export: fc'_i = F_i (I + s B_i A_i), composed in FP32 (the paper `merged()` style), written by the paper's
  unchanged `export()`.
- **The drafter is unchanged at step 0:** the merged export is bit-identical to the unadapted fc weight, and the training
  forward is bit-identical to the paper's identity-initialized `maps_full` forward (T3; on GPU: gate I1).
- Note (for the reader of the result): since F_i is invertible, F_i·2B_iA_i spans any rank-r update of the fc column
  block; the arm is a per-stream rank-r correction *parameterized in front of* the frozen fusion.

**Factorized maps `maps_r384/768`**: the paper's rank-r map kind (`MapProjection(weight, r)`, PCA init) unchanged.
Its basis file must hold ≥ r columns; L1's S1 files hold 128 (paper `pca.py` keeps the top 128). The minimal faithful
fix is D1 below (widened PCA, gated against L1's basis).

### 2.2 Fixed recipe (L1's = the paper's E2 placement recipe; unchanged)

- Data: L1's regenerated S1 data and manifests, subsets 43 (sweep) and 44 (final), 4,096 examples each, on node08
  (read-only). Response cap 4,096.
- AUF, 32 anchors; 512 updates (1 epoch); global batch 8 on 2 GPUs (microbatch 2, accumulation 2); AdamW, wd 0; 5% warmup
  then cosine; clip 1; seed 42 (init, shuffle, anchors 42000 + rank·3000 + microbatch); final checkpoint; paper `export()`.
- Code: the paper's `fit_lora.py` through L1's unchanged `l1_fit.py` (AST: 1e-4 → LR, --kind choices → KINDS).

### 2.3 Sweep (L1's design)

- LR grid {3e-5, 1e-4, 3e-4, 1e-3}; all 5 arms × 4 LRs × 3 targets on subset 43: **60 fits**.
- Subset 44 is fitted at the selected LR only: **15 fits**. The test uses both subsets.

### 2.4 Dev split and selection rule (L1's, unchanged)

- Dev: L1's frozen 64-prompt dev split (`rows[0::2]` of L1 `data/dev/<d>_dev.json`), one timing pass per subset-43 fit.
- Rule: L1's `select_lr.choose` (and `load`, which checks every dev row's ID and prompt tokens against L1's frozen split),
  imported unchanged: dev mean request TPS; every LR within 2% of the best is tied; higher pooled τ wins, then higher TPS,
  then smaller LR. Applied separately to each (arm, target).
- Diverged/failed fits are recorded and excluded, not retried; if all four fail, "no stable configuration". Test prompts
  are never used for selection. The full four-LR dev table is reported.

### 2.5 Stage-1 test and reporting (L1's protocol)

- Canonical evaluator (`paper_expansion_20260919/evaluate.py`) through L1's `l1_eval.py`: the 128 Table-2 prompts, BF16
  SDPA, greedy, seed 0, cap 2,048, the paper's warmup, node08 L40S.
- Passes: **1 per checkpoint** (L1's convention for every arm other than `maps_full`), subsets 43 and 44.
- **Native: 3 fresh passes per target in this campaign.** L1's rule (L1 README §2.5/D6) is "re-measured in the same
  campaign"; L1b is a separate campaign, so L1's natives are **not** reused as the stage-1 denominator. L1's natives are
  shown beside (drift = ours / L1's), and a secondary column gives x L1 native for reading beside L1's rows.
- x native per target = mean over subsets 43/44 (both shown); HM over GSM8K, KiCad, NanoCoder; τ, cap hits, params.
  L1's rows are reprinted from L1 `results.json`. Every run is reported.

### 2.6 Stage 2: efficiency frontier (L4's protocol; highest priority)

Goal: the smallest (map size, number of training examples) at which maps reach drafter LoRA's full-data speedup.

- **Protocol = L4's** (L45 README §2.1–2.3), reused read-only: N-example prefix manifests of L1's subset 43
  (`l45_maps_vs_lora_20261107/manifests/4b_<d>_subset43_n<N>.json`), **N/8 updates** with the paper's small-data schedule
  (L45's `l4_fit.build_module`: L1's transform + 512 → N/8, 4096 → N), one epoch, everything else L1's.
- **New cells** (subset 43, one seed, as L4):
  - correction maps `mapsdelta_r180` at N ∈ {16, 128, 512, 2,048} and `mapsdelta_r384` at N ∈ {128, 512, 2,048};
  - drafter LoRA `body_r16` (same size as r180) and `body_r64` at N ∈ {128, 512, 2,048}.
  That is **39 fits** (N = 16 only for r180, the cheap case).
- **Already exists, not rerun:** `maps_full`, `body_r128`, `maps_r128`, `body_r11` at N ∈ {16, 128, 512, 2,048} (L4).
  N = 4,096 endpoints: L1 (LoRA, `maps_full`, `maps_r128`) and L1b stage 1 (correction and factorized maps).
- **LR:** each method's dev-selected LR per target, the same for every N (as L4): `body_r16`/`body_r64` from L1's
  `selection.json`; `mapsdelta_r180/384` from L1b stage 1. Stage 2 therefore starts after the stage-1 selection
  (gate G4); [`l1b_bind.py`](l1b_bind.py) writes `validation/s2_binding.json` and records both selection files' SHA-256.
- **Evaluation = L4's on-task protocol:** the 128 Table-2 prompts (canonical case = L1's test case), cap 2,048, greedy,
  BF16 SDPA, seed 0, node08, **one timing pass**. Metric: **x unadapted = TPS / L1's native mean (3 passes, L1 test)**,
  L4's denominator, so every cell lands in L4's table. Drift check: this campaign's stage-1 natives / L1's natives.
- **Pre-registered targets** (L1 test x native, mean over subsets 43/44):
  `body_r128` GSM8K 1.358, KiCad 2.441, NanoCoder 1.108, HM 1.464; `body_r64` 1.392 / 2.286 / 1.079, HM 1.441.
  A method **reaches** a target at N if x ≥ **0.98 ×** target (the 2% band = one-pass timing noise, L1's tie band).
- **Reported:** for every method, the smallest N reaching each target (per task and in HM); for every family (full maps,
  correction maps, factorized maps, drafter LoRA) and every N, the smallest parameter count reaching it; the full
  x-vs-N and x-vs-params tables (N = 16 … 4,096; 3.2 M … 73.4 M parameters); training time from the fit summaries.
  The N ≤ 2,048 points are subset 43, pass 0; the N = 4,096 point is the subset-43 test cell (pass 0 where it exists;
  L1's `maps_full` has 3 passes, its pass-0 value comes from L45's results), with the two-subset mean shown beside it.
  Every cell is reported, including those where LoRA wins. "N× fewer examples" also means N× fewer updates (one epoch);
  this is not a fixed-compute comparison (as L4).

### 2.7 Default-LR readout

- **Dev (existing data):** L1's dev table at LR 1e-4 vs the selected LR for every L1 arm (x L1 dev native, τ) — §1.
- **Test (7 new evaluations):** L1's subset-43 sweep fits at LR 1e-4 of `body_r128` and `body_r64` (3 targets each)
  and `maps_full` KiCad (`maps_full` GSM8K/NanoCoder were selected at 1e-4 already). One pass, x L1 native, beside L1's
  tuned subset-43 cell (and its pass 0 when an L1 node copy is given). Checkpoints are L1's (read-only); their export
  SHA-256 come from L1's independent export audit (L1 `validation/dev_plan.json`).

### 2.8 Failures

Diverged fits are not retried and are reported. Infrastructure failures (node fault, preemption, TIMEOUT) are resumed
with the identical contract (`resume.pt` for fits, per-prompt rows for evaluations). Grid-edge selections (1e-3 or 3e-5)
are reported (`selection.json: grid_edge_hits`); the grid is not extended (L1's grid is part of the protocol).

## 3. Code reuse and how the recipe stays the paper's

All reused code is unchanged and SHA-256-pinned in [`common_l1b.py`](common_l1b.py) (`L1_NODE`, `L1_LOCAL`, `L45_NODE`,
`L45_LOCAL`); every wrapper refuses on a mismatch, locally and on node08 (under the extraction lock).

| Reused file | SHA-256 | Used by |
|---|---|---|
| `experiments/paper_expansion_20260919/fit_lora.py`, `evaluate.py`, `common.py`, `aggregate.py` | `ffda0371…`, `ddc05c57…`, `65187d9d…`, `69a00fc2…` (L1 `pinned.py`) | fits, evaluations, metrics |
| `experiments/dflash_auf32_20260912/{model,objectives,common}.py` | `05c2ff57…`, `0e148eeb…`, `7ab8b573…` (= E2 fit pins) | all L1b fits |
| `experiments/dflash_five_ba32_20260912/pca.py`, `common.py` | `f558f26d…`, `7ab8b573…` | widened PCA (D1) |
| L1 `l1_fit.py`, `common_l1.py`, `pinned.py` | `717e9544…`, `993ecaee…`, `bd71442b…` | stage 1 (`build_module`, `install`, `preimport`) |
| L1 `l1_eval.py` + `data/dev/{math,kicad,nanocoder}_dev.json` | `6cce7165…`, `8ce8babc…`, `4b7f80bc…`, `682ffb26…` | every evaluation |
| L1 `export_index.py` (Amendment A2) | `534b3998…` | export audit (`compare`, `gamma`) |
| L1 `audit_fits.py`, `audit_evals.py`, `select_lr.py`, `verify_contracts.py` | `74b08418…`, `f8eacbd5…`, `3645d0aa…`, `3ceac3a2…` | local audits, selection rule, static diff |
| L1 `validation/{eval_templates,s1_receipt,dev_plan,test_plan,pca_sha256}.json`, `selection.json`, `results.json`, `audit/fit_preflight_audit.json` | pinned | templates, manifests, ref checkpoints, endpoints, identity references |
| L45 `l4_fit.py`, `common_l45.py`, `data/manifest_index.json`, 12 prefix manifests | `9ac341cc…`, `d09b1184…`, `9d36e7e9…`, pinned | stage 2 (`build_module`, `install`, `check_prefix`) |
| L45 `audit_fits.py`, `audit/fit_preflight_audit.json` | `79feb0aa…`, `b7b905f5…` | stage-2 contracts, identity references |

**Fits** ([`l1b_fit.py`](l1b_fit.py)). The compiled `fit_lora` module comes from L1's `build_module` (stage 1) or L45's
(stage 2); L1's `install` (stage 1) or L45's (stage 2, which calls L1's) rebinds as for L1/L4. L1b then rebinds only
`HERE` (this package), `execution_guard` (this policy), `source_hashes` (L1's/L45's map + `l1b/l1b_fit.py`,
`l1b/common_l1b.py`, `l1b/l1b_mapsdelta.py` + the audited widened PCA files), `KINDS` (argparse choices) and
`load_model`, which calls L1's `load_model` (→ the paper's) after preparing the same historical module the paper's
`load_model` imports for these kinds (`dflash_auf32_20260912/model.py`, via L1's `preimport`):
- `mapsdelta_r<r>`: `install_build(model)` adds one build branch — the paper's `build('maps_full')` runs unchanged with
  the module global `MapProjection` bound to a `MapsDelta(r)` factory during that call only (restored in `finally`).
  `MapsDelta` subclasses the paper's `MapProjection`, so the unchanged `export()` merges it. Export of every existing
  kind is byte-identical before/after (T3); the real `build()` on the meta device gives the right module and counts (T4).
- `maps_r384/768`: `model.R` → this package's widened PCA root (L1 did the same for `maps_r128`).
- `body_r16/64` (stage 2): L1's own kinds (L1's `VARIANTS` extension).
- **Routing note (D2):** the paper's `load_model` sends only the literal kind `maps_r128` to `dflash_five_ba32_20260912`;
  `maps_r384/768` therefore run in `dflash_auf32_20260912/model.py`. Both files have identical ASTs except the
  `VARIANTS` list (not read on the `maps_` path), and their `common.py`/`objectives.py` are byte-identical (V4), so the
  `MapProjection`, `build()` and `export()` are the five_ba32 ones; the contract pins truthfully record auf32.

**Evaluations** ([`l1b_eval.py`](l1b_eval.py)). L1's `l1_eval` is loaded unchanged (its `_pop_split`, `resolve_case`,
code map); L1b rebinds `HERE`, `execution_guard` and `source_hashes` (+ `l1b/l1b_eval.py`). An L1b contract equals L1's
audited template of the same (target, split, method) except `checkpoint_sha`, `timing_pass` and one code entry (T7
proves the code map locally; gate G2 requires the exact prediction). Stage 2 uses the same wrapper: L4's on-task case is
the canonical case = L1's test case, so the protocol is L4's and only the code map differs from L4's contracts.
(L45's `l45_eval.py` refuses checkpoints outside L45/L1 by design, so it is not wrapped.)

**Widened PCA** ([`l1b_pca.py`](l1b_pca.py), D1). The paper's `pca.py` runs unchanged except one AST substitution: its two
literals 128 (line 11: top-k slice and orthogonality check) → `PCA_TOPK` = 768; back-substitution gives the original AST
(V3). Same S1 subset-43 features (symlinks in L1's manifest order, L1 `s1_pca.py`'s rule), same algorithm; output in
this package. Gate G1 requires the eigenvalues and the first 128 columns to equal L1's audited bases (expected bit-identical).

**Contract diff, expected** ([`l1b_verify.py`](l1b_verify.py), output in `audit/static_contract_diff.txt`):
- Fits vs L1 (stage 1) / L4 (stage 2) `maps_full` contract of the same target, subset, N and LR: `kind` and
  `implementation.l1b/*` only (pins, manifest, recipe, epochs, batch, anchors identical).
- Evaluations vs L1's audited template: `checkpoint_sha`, `timing_pass`, `code.l1b/l1b_eval.py` only.

## 4. Identity proofs

| # | Claim | Where | Status |
|---|---|---|---|
| P1 | The L1b wrapper with kind `maps_full`: implementation map minus `l1b/*` = L1's audited map; the contract digest equals L1's released `maps_full` contract for 3 targets × 4 LRs | T2 (CPU) | **12/12 pass** |
| P2 | Stage-2 map minus `l1b/*` = L45's audited map; module = L45's (N/8 updates) | T2 (CPU) | pass |
| P3 | `mapsdelta` at step 0: `merged()` == F exactly, its BF16 cast == the unadapted fc weight; forward == the paper's identity-maps forward bit for bit (BF16 autocast and FP32); the paper's export writes F | T3 (CPU, real sizes) | pass |
| P4 | A_i == PEFT 0.20 `lora_A` bit for bit (same RNG state); B = 0; scaling 2 | T3 | pass |
| P5 | Real `build()` (meta device) for `mapsdelta_r180/768` and `maps_full`: right module, 25,600 r / 32,768,000 trainable, rest frozen, AUF on, globals restored | T4 | pass |
| I1 | GPU: every `mapsdelta` preflight's step-1 loss (computed before any update) == L1's `maps_full` preflight step-1 loss of the same target, exactly | gate G2 | pending |
| I2 | GPU: `maps_full` through `l1b_fit.py`: contract minus `l1b/*` == L1's preflight contract; step-1 loss identical; step-2 reported (flag if rel. diff > 1e-3) | gate G2 | pending |
| I3 | GPU, stage 2: `mapsdelta` (N) == L45 `maps_full` (N) and `body_r16/64` (N) == L45 `body_r128` (N) step-1 losses, exactly | gate G7 | pending |

(L1's own records confirm the premise of I1/I3: its `mapsfull_body_r128` preflights reproduced `maps_full`'s step-1 loss
exactly in separate jobs, and L4's `body_r11` reproduced `body_r128`'s.)

## 5. Deviations (none changes a recipe, prompt, renderer or evaluator)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | `maps_r384/768` PCA bases from `pca.py` with top-k 768 instead of 128 (one AST substitution) | L1's S1 PCA files hold 128 columns (6.66 MB each = 5 × 2560 × 128 FP32, checked on node08); the paper code slices `basis[:, :rank]` | Same algorithm/data; first 128 columns gated equal to L1's |
| D2 | `maps_r384/768` run in `dflash_auf32_20260912/model.py` (the paper's `load_model` routes only `maps_r128` to five_ba32) | No edit of `fit_lora.py` routing | Identical code on the maps path (V4); pins say auf32 |
| D3 | No dev native in L1b | Selection compares LRs of one arm (raw TPS) | Dev x native is informational, vs L1's dev native |
| D4 | Stage-1 native re-measured (3 passes) | L1's same-campaign rule | L1's native shown as drift check |
| D5 | Export audit for `mapsdelta` uses γ_{2560+r} as specified; the identity add is one more FP32 rounding, so the strictly rigorous bound is γ_{2561+r} (A2's tolerance has no spare factor: BF16 unit roundoff is 2^-8) | as specified by the lead | Difference = one unit roundoff on S (< 0.04%); the index records the verdict under both; a failure of only the specified bound goes to the reviewer |
| D6 | Stage 2 is subset 43, one seed, one pass (as L4) | Budget; one table with L4 | No subset spread for N < 4,096 |
| D7 | Stage-2 LR = the full-data dev-selected LR at every N (as L4) | Each method tuned once; the paper used one LR across N | LR tuned at 512 updates; same for every method |
| D8 | For factorized maps the A2 worst-case bound is loose (|B||A| ≫ |BA|), as for L1's `maps_r128` | Inherent to the bound | Sparse small corruptions are caught by the 1% mismatch limit (T6) |

## 6. Runbook (ordered; each gate must pass before the next submission)

Each GPU stage has its own policy flag; the user sets it only after the previous gate. Render with
`python3 -B l1b_jobs.py --stage <s>`; every submit script takes `AFTER=<jobid>` and uses dependency lanes (≤ 4 GPUs,
2-GPU fits in 2 lanes, 1-GPU evaluations in 4). Check `squeue -u yashas.kotre` first (L45's L4/L5 jobs are running).

**G0 — local preparation (done).**
- `python3 -B l1b_tests.py --tmp <scratch>` → ALL CPU TESTS PASSED (9/9; `audit/cpu_tests.json`).
- `python3 -B l1b_verify.py` → static part identical (`audit/static_contract_diff.txt`).
- `python3 -B l1b_dryrun.py --tmp <scratch>` → DRY RUN PASSED (`audit/dryrun.json`): every CPU tool in runbook order on
  synthetic node outputs in an isolated scratch root, incl. two negative checks (an I1 loss one ulp off; an evaluation
  contract without the l1b entry), both refused.
- `python3 -B l1b_bundle_check.py --out <scratch>` → BUNDLE COMPLETE (alone: 2,166 members, 106 MiB, builder IMPORT_CHECK ok;
  node simulation L1 + L45 + L1b ok).

**Before G1:** reserve GPU-hours in `turing_budget.json`. Build and copy the bundle (**this package only; no `TREES`
additions are needed**; the bundle carries no L1/L45 file, so it can never overwrite their node files — L1's and L45's
files on node08 are byte-identical to the pinned local ones, checked read-only 2026-11-07, and re-checked by every job):
```
python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l1b_lowrank_maps_20261107
scp rebuttal/runs/node_stage_20261106/dist/code_bundle.tar turing:~/spec_decode/rebuttal/l1b_code_bundle.tar
```
Copy right after building (`dist/` is shared). **Rebuild and copy after every gate** (releases live in `validation/`).
Copy `jobs/` to `~/spec_decode/rebuttal/l1b/` on Turing.

**G1 — PCA** (`pca_authorized`): `bash jobs/submit_pca.sh` (1 GPU, ~1 min). Fetch, then
`python3 -B l1b_audit_pca.py <copy>` → `validation/pca_sha256.json` (or NOT RELEASED; a divergence from L1's 128 columns
needs `--accept-divergence "<reason>"`). Optional cross-check: `ssh turing sha256sum /scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1b_lowrank_maps_20261107/s1/pca_root/setup/*.pt`.

**G2 — preflights** (`fit_preflight_authorized`, then `eval_preflight_authorized`):
`bash jobs/submit_fit_preflight.sh` (18 two-update fits; 0.3 GPU-h), then
`AFTER=<last fit-preflight job> bash jobs/submit_eval_preflight.sh` (6 bounded runs; mapped = `mapsdelta_r180` preflight export).
Fetch, then `l1b_audit_fits.py --stage preflight <copy>` (standard checks + I1 + I2; stages the 60 sweep releases),
`l1b_audit_evals.py --stage preflight <copy>` (exact prediction from L1's templates; stages templates + 9 native
releases), `l1b_verify.py <copy>`.

**G3 — sweep** (`fit_sweep_authorized`): `bash jobs/submit_sweep.sh` (60 fits in 2 lanes + 3 CPU export audits;
8.1 GPU-h, ~2 h wall). Fetch, then `l1b_audit_fits.py --stage check <copy>`, `l1b_audit_evals.py --stage dev <copy>`.
Any export index with `passed: false` stops the gate (D5: look at `rigorous_gamma_2561_plus_r`).

**G4 — dev** (`eval_dev_authorized`): `bash jobs/submit_dev.sh` (60 runs, 4.2 GPU-h, ~1.1 h). Fetch, then
`l1b_select.py <copy>` → `selection.json`; `l1b_audit_fits.py --stage final`; `l1b_jobs.py --stage final_fit`.
**Stage 2 can start here (G7)**, in parallel with G5/G6 subject to the 4-GPU cap.

**G5 — final fits** (`fit_final_authorized`): `bash jobs/submit_final_fit.sh` (15 fits + 3 export audits; 2.0 GPU-h).
Fetch, then `l1b_audit_fits.py --stage check`, `l1b_audit_evals.py --stage test <copy>`, `l1b_jobs.py --stage test`.

**G6 — stage-1 test** (`eval_test_authorized`): `bash jobs/submit_test.sh` (30 mapped + 9 native; 5.3 GPU-h, ~1.4 h).

**Readout — default LR** (`ref_eval_authorized`; any time after G2): `l1b_audit_evals.py --stage ref`, rebuild bundle,
`bash jobs/submit_ref_eval.sh` (7 runs; 1.0 GPU-h).

**G7 — stage-2 preflights** (after G4; `s2_fit_preflight_authorized`): `l1b_bind.py`; `bash jobs/submit_s2_fit_preflight.sh`
(13 fits; 0.2 GPU-h). Fetch, then `l1b_audit_fits.py --stage s2_preflight <copy>` (I3 + N/8 schedule check),
`l1b_audit_fits.py --stage s2_release`, `l1b_jobs.py --stage s2_fit`.

**G8 — stage-2 fits** (`s2_fit_authorized`): `bash jobs/submit_s2_fit.sh` (39 fits + 3 export audits; 1.6 GPU-h,
~0.4 h). Fetch, then `l1b_audit_fits.py --stage check`, `l1b_audit_evals.py --stage s2 <copy>`, `l1b_jobs.py --stage s2_eval`.

**G9 — stage-2 evaluations** (`s2_eval_authorized`): `bash jobs/submit_s2_eval.sh` (39 runs; 7.0 GPU-h, ~1.8 h).

**Aggregate:** `python3 -B l1b_aggregate.py <copy> [--l1-copy <L1 node copy>] --l45-results <L45 results.json>` →
`results.md`, `results.json` (stage 1, readout, stage 2; sections appear as their inputs exist); `l1b_verify.py <copy>`.
After it: update `plan.md` §9, `tracker.md`, `directory_structure.md`, `experiment_logs/` (repo policy; not done here).

**Fetching a node copy** (read-only, from the laptop):
```
R=yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1b_lowrank_maps_20261107/
rsync -a --exclude 'model.safetensors' --exclude 'resume.pt' --exclude 's1/pca_root/' "$R" <copy>/
```
(`s1/pca_compare.json` is small and kept; the PCA files and checkpoints stay on the node; `l1b_export_index.py` audits there.)

## 7. GPU-hour estimate

Unit costs = sacct means of the same job types on node08 (2026-11-07), rounded up: L1 fits math/NanoCoder 3.1–3.2 min,
KiCad 5.5 (× 2 GPUs); L1 dev mapped 1.2 / 2.3 / 8.6 min (max 12.6); L1 test mapped 2.4 / 3.6 / 14.1, native 2.9 / 3.7 /
30.1; L1 PCA 0.85; L1 preflights 0.4–0.8; L4 fits by N (16/128/512/2,048) 0.35/0.43/0.68/1.70 (math), 0.37/0.53/1.02/3.02
(KiCad); L4 KiCad evaluations N = 16: 29.5–48.1, N = 128: 26.7–28.6, N = 512: 20.1. Details: `jobs/estimate.json`
(`python3 -B l1b_jobs.py --estimate`).

| Stage | Jobs | GPU-h (expected) | Time-limit envelope (GPU-h) | Wall (h) |
|---|---:|---:|---:|---:|
| G1 PCA | 1 | 0.02 | 0.25 | 0.02 |
| G2 fit preflights | 18 | 0.30 | 6.0 | 0.07 |
| G2 evaluation preflights | 6 | 0.08 | 1.0 | 0.03 |
| G3 sweep (+3 CPU export audits) | 63 | 8.13 | 50.0 | 2.0 |
| G4 dev | 60 | 4.23 | 25.0 | 1.1 |
| G5 final fits (+3 CPU) | 18 | 2.03 | 12.5 | 0.5 |
| G6 test (30 mapped + 9 native) | 39 | 5.31 | 19.5 | 1.4 |
| **Stage 1** | | **20.1** | 114.3 | 5.1 |
| Default-LR readout | 7 | **1.0** | 3.8 | 0.3 |
| G7 stage-2 preflights | 13 | 0.22 | 4.3 | 0.06 |
| G8 stage-2 fits (+3 CPU) | 42 | 1.55 | 19.5 | 0.4 |
| G9 stage-2 evaluations | 39 | 6.98 | 21.7 | 1.8 |
| **Stage 2** | | **8.75** | 45.5 | 2.2 |
| **Total** | | **≈ 29.9** (target ≤ 40) | 163.6 | 7.6 |

Time limits (pre-registered): stage-1 fits 25 min (L1's amended limit); dev KiCad 45 / others 15; test (and readout)
KiCad 50 / others 20 (KiCad native 30.1–30.9 min fits); stage 2 = L4's: fits 15, evaluations KiCad 60 / others 20;
preflights 10; PCA 15; CPU export audits 60/30/30 (2 CPUs, 16G, not billed as GPU). The envelope is what Slurm reserves
(GPUs × limit); the expected cost is the first column.

## 8. Risks

1. **Grid edge.** LoRA-style arms often select 1e-3 (L1). If correction maps also sit at the edge, they may be
   under-tuned; reported, not extended (§2.8).
2. **`maps_r384/768` may stay poor** (still a projection, 1,792/2,176 discarded directions at init). That is a result.
3. **Stage-2 KiCad at N = 16** may decode slower than native (L4's `maps_full`/`maps_r128` N = 16 took 42–48 min);
   the 60-min limit covers it; a TIMEOUT is resumed from the per-prompt rows.
4. **L1/L45 files change.** If L1 or L45 amends a pinned file, L1b refuses until the pins are updated in a dated
   amendment. L45 is still running (L4 evaluations, L5); its pinned files are code/manifests/preflight records that its
   remaining stages do not rewrite. The stage-2 aggregate needs L45's `results.json` (after L45's G5).
5. **Bundle-extraction race.** A concurrent re-extraction while a job imports a shared file would crash the job (no wrong
   result); resubmit. Hash checks run under the lock with 5 retries.
6. **D5** (one-rounding gap in the specified bound) cannot produce a false pass of a wrong export in practice; a false
   failure is decided by the reviewer with the recorded rigorous verdict.
7. **4-GPU cap.** L45 (L5) and other packages share node08: chain with `AFTER=`.

## Files

| Path | Role |
|---|---|
| `common_l1b.py`, `execution_policy.json` | constants, arms, stage-2 cells, targets, L1/L45 pins, helpers; policy (all false) |
| `l1b_mapsdelta.py` | correction maps (`MapsDelta`, `install_build`) |
| `l1b_fit.py`, `l1b_eval.py`, `l1b_pca.py`, `l1b_export_index.py`, `l1b_node_check.py` | GPU/CPU job entry points and the node prerequisite check |
| `l1b_jobs.py` → `jobs/<stage>/*.sbatch`, `jobs/submit_<stage>.sh`, `jobs/schedule_<stage>.json`, `jobs/estimate.json` | rendering only (renderable now: pca, fit_preflight, eval_preflight, sweep, dev, ref_eval, s2_fit_preflight) |
| `l1b_audit_pca.py`, `l1b_audit_fits.py`, `l1b_audit_evals.py`, `l1b_select.py`, `l1b_bind.py`, `l1b_verify.py`, `l1b_aggregate.py` | gates, releases, selection, binding, contract diff, results |
| `l1b_tests.py`, `l1b_dryrun.py`, `l1b_bundle_check.py`, `audit/` | CPU tests, end-to-end dry run, bundle check, their outputs |
| `package_sha256.txt` | SHA-256 of every package file at preparation time |

### Operational note (2026-11-07)
The first readout submission (59868–59874) was made before `l1b_audit_evals.py --stage ref` had staged its releases; all
7 jobs stopped in ~11 s at `require_release` (no output, no GPU work). Releases staged, bundle rebuilt, the 7 jobs
resubmitted unchanged.

### Amendment A1 (2026-11-07 22:45 IST, user decision)
The user moved the correction-map family (`mapsdelta_r180/384/768`) and the whole stage 2 (efficiency frontier, which
was built on the correction maps with LoRA r16/r64 as comparators) to plan **Phase 2**. All 36 correction-map dev jobs
were cancelled (26 never ran; the 10 that had completed are kept on node08 but are not read, aggregated or reported).
Stage 1 continues for the factorized maps `maps_r384` / `maps_r768` only. Before the selection step,
`common_l1b.S1_KINDS` is restricted to the factorized kinds so that selection, final fits, test releases and the
aggregate cover only them (the change is recorded with its hash; dev-stage releases were already consumed). The
default-LR readout (done) is unaffected.
