# T1 objectives package: S2 data, E10(b) loss-only grid, E6 Eq. 5 ablation, E5 hybrid (pre-registered 2026-11-07)

**Status: prepared, NOT launched.** Every flag in `execution_policy.json` is `false`. Nothing was submitted, cancelled or
written on Turing. Turing was used read-only: `ls`, `cat`, `sha256sum` (all 16,384 saved T1 token files), `sacct`,
`squeue`, `df`, `python3` reading JSON files only, and `tar -c` to stdout to copy the first 8 saved token files into
`tests/fixtures/`. Everything below was fixed before any S2, E10b, E6 or E5 output existed. Any later change goes into the
Amendments section with its date and reason.

Pair: **T1 = Qwen3-8B target ← Qwen3-4B DFlash drafter** (`experiments/dflash_phase2_20260913/configs/T1.json`).
Plan rows: S2, E5, E6, E10 (cross-model part b) in [`../../plan.md`](../../plan.md) §3.0/§3.5. Tracker: T-W1, T-W2, Z-W1b/Z-Q2.

## 1. Reviewer items

| Item | Reviewer text | Experiment | What it measures |
|---|---|---|---|
| 24zd W1b / Q2 | "Table 22 compares complete training recipes rather than varying only the objective ... Do you have a comparison that holds the data, initialization, and optimization schedule fixed while changing only the loss?" | **E10b** | Reconstruction (Eq. 5) vs AUF vs decaying CE for cross-model transfer with the same data, init, optimizer, schedule, update count and LR (two common LRs). |
| 1TGT W2 | "what additional benefit does matching each feature stream provide beyond matching the fused context? (Equation (5)) Is this mainly intended for stable training or to improve transfer performance?" | **E6** | Eq. 5 with both terms vs per-stream term only vs fused-context term only, canonical recipe otherwise; transfer (τ, ×native) and training behaviour (both terms' trajectories, clipped-step fraction, final per-stream/fused errors in- and out-of-sample). |
| 1TGT W1 | "When is feature alignment sufficient ... and when would direct supervision on the output of new targets also be needed?" | **E5** | Joint reconstruction + λ·AUF (same maps, same data, same schedule) vs reconstruction only vs AUF only, per workload. |

## 2. What the paper actually used (determined from local records; `reference/paper_reference.json`)

* **Table 22, cross-transfer block** (`ICLR_v2/sections/objectives_table.tex`, caption: "Cross-transfer uses 8,192
  trajectories, and each row uses its objective's full recipe"). The rows are the Phase 2 T1 fits on the **first 8,192**
  of the 16,384-trajectory T1 cohort: AUF = `T1_sweep_auf_n8192_a32_e3`, decaying CE = `T1_sweep_decay7_n8192_a32_e3`
  (both `experiments/dflash_phase2_20260913/t1_sweep/train.py`, LR 1e-4, 32 anchors, 3 epochs = 3,072 updates), MSE50 =
  `T1_mse50_n8192_e3_lr0.001`, MSE100 = `T1_mse100_n8192_e3_lr0.001` (LR 1e-3). `prepare_package.py` recomputes the Table 22
  ×native values from the saved evaluation records and reproduces them to the printed precision (AUF, decaying CE, MSE50).
  So Table 22's token rows differ from its MSE rows in **LR and supervised positions**, not only the loss (the paper's own
  record says so: "these are **recipe comparisons**, not losses isolated at one common learning rate", `phase2_results.md`,
  "Data, coverage and training loop").
* **The canonical T1 fit** `T1_mse25_n16384_e3_lr0.001` (one of the three fits averaged in Tables 3/4; the paper's
  `0a910656…` checkpoint) was produced by `experiments/dflash_mse25_20260914/train.py`: its summary's `rerun_source_sha256`
  `7947c7dc…` equals the phase2 digest of that file today. Data path: phase2 dense capture (`dflash_phase2_20260913/
  capture.py`, 16,384 records, contract `d24623bd…`, 5,010 s on node08) → 50% paired source capture
  (`dflash_mse50_20260914/capture_phase2.py`, 3,326 s, `previous_source_relative_error` 0.0 for all 16,384) → nested 25%
  view (`dflash_mse25_20260914/cache_view.py`). First/last logged loss 7.913090 / 0.239890; 1,494.6 s on 2 GPUs.
* The two loops (`t1_sweep/train.py`, `mse25/train.py`) are line-for-line identical in optimizer, LR schedule, epoch
  shuffles, micro-batching, clipping, DDP, checkpointing and export; they differ only in where the cell comes from and
  which cache view feeds the batch (`diff` in §9). Both import `assets.load_training`, `interfaces.Interface`/`Reconstruction`
  and the pinned AUF objective (`dflash_auf32_20260912/objectives.py`) unchanged.
* `experiments/paper_expansion_20260919/fit_cross.py` is the later re-implementation of the same MSE recipe (subsets 43/44,
  matched, mixed fits). It has **no loss options** (it builds `Reconstruction` only), so it cannot run AUF/CE arms.
* The paper's equal-LR precedent is the identity retry (`experiments/dflash_identity_20260915`): LR 1e-3 for all three
  losses, but it also changed the initialization (rectangular identity), which the paper notes ("token-loss changes are
  not an initializer-only intervention", `ICLR_v2/build_evidence.py`).
* Saved trajectories survive: `/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json` (sha256 `11f0feab…`)
  and all 16,384 `tokens/<id>.json`, re-hashed read-only on 2026-11-07 = the 2026-09-25 pins (`data/t1_tokens.sha256`).
  The node08 caches (dense, half, mse_cache) were purged with the scratch. **No regeneration is needed.**

**Choice of capture path (deviation from the suggested route, with reason).** The lead suggested re-capturing as
`mixed_fit_t1_20260925/capture_math.py` did (canonical `collect_missing.capture`, 25% positions only). This package instead
re-runs **the paper's own T1 capture chain** (phase2 `capture.py` → mse50 `capture_phase2.py`) on the same saved
trajectories, because (i) it is exactly how the canonical T1 fit and every Table 22 row got their data, (ii) the token
objectives need the dense target context that only `capture.py` stores (the 25%-only canonical capture cannot feed AUF/CE),
and (iii) one data lineage then feeds every arm: the MSE arms' target features are literally slices of the same dense
tensors the AUF/CE arms read (checked exactly by `audit_s2.py`). Like `capture_math.py` it imports saved token IDs and
generates nothing. The 16,384-record dense cache also serves L6 (drafter LoRA behind a projection, AUF-trained) if wanted.

## 3. Pre-registered design

### 3.1 S2 data (re-capture, no generation)

| Stage | Code (unchanged, from its original path) | Output (node08, this package) | Expected | Paper record it must match |
|---|---|---|---|---|
| dense | `dflash_phase2_20260913/capture.py --config configs/T1.json --examples 16384` via `s2_dense.py` | `s2/dense/T1/<p2digest(id)>.pt` (~883 GB) | 90 min, 1 GPU | `results/node08/cache/T1/summary.json`: contract `d24623bd…`, 16,384 examples, code map (only the 2 T2 files added later differ) |
| half | `dflash_mse50_20260914/capture_phase2.py --pair T1 --segment prompt_response --examples 16384`, 2 shards, via `s2_half.py` | `s2/half/cache/prompt_response/T1/` (~718 GB) | 2 × 32 min, 1 GPU each | `results/node08/dflash_mse50_20260914/cache/prompt_response/T1/worker_0.json`: per-id 50% position counts, lengths, prompt lengths (all 16,384 must be equal) and `previous_source_relative_error` 0.0 |

Records keep the paper's contract (`revision(T1.json)` = `d24623bd…`): only `capture.path(cache_root)` and the release
functions are rebound. Rollouts: Qwen3-8B, greedy, non-thinking, response cap 4,096, 21,547,858 tokens (19,708,832 response;
1,518 capped); first 8,192: 10,769,531 tokens. 25% positions: 5,398,695 (first 8,192: 2,698,234).

### 3.2 E10b: loss-only grid (24zd Q2)

**Common setting (fixed for every cell, determined from the paper's code):** the Table 22 data (first 8,192 trajectories of
the canonical cohort, cohort order); five Xavier-uniform maps from the seeded generator (seed 42; the paper's cross-model
init, *not* the identity retry's init); AdamW β (0.9, 0.999), ε 1e-8, weight decay 0; gradient clip 1; 5% linear warmup then
cosine to 0; 3 epochs = **3,072 updates**; global batch 8 = 2 GPUs × 2 examples × 2 accumulation; seed-42+epoch shuffles;
`torch.manual_seed(42000+rank·3000+2·step+micro)` before every micro-batch (anchor sampling); final checkpoint; BF16 cached
features, FP32 maps; export = one folded BF16 `fc.weight`. Every cell runs through the paper loops named above, which share
these lines verbatim. **Only the loss varies, at each of two common learning rates**: 1e-4 (the token objectives' paper LR)
and 1e-3 (the reconstruction recipe's LR and the identity retry's equal LR). Using both LRs for every loss removes the LR
confound without guessing which LR is "fair".

| Arm | Loss | Supervised targets per example | LR 1e-4 | LR 1e-3 |
|---|---|---|---|---|
| MSE25 | Eq. 5 (per-stream + fused-context normalized MSE) | features at the canonical 25% prompt+response positions (fixed across epochs) | `e10_mse25_lr1e-4` (new: paper cell with lr changed) | `e10_mse25_lr1e-3` = **paper cell** `T1_mse25_n8192_e3_lr0.001` |
| MSE32 | Eq. 5 | features at 32 response positions (the token objectives' per-example count and response-only scope; t1_sweep's own MSE path) | `e10_mse32_lr1e-4` (*optional*) | `e10_mse32_lr1e-3` = **paper cell** `T1_sweep_mse_n8192_a32_e3` |
| AUF | accept-until-fail CE (Eq. 3) | 32 anchor blocks × 15 labels over the response, resampled each step | `e10_auf_lr1e-4` = **Table 22 row** `T1_sweep_auf_n8192_a32_e3` | `e10_auf_lr1e-3` (new) |
| Decaying CE | DFlash CE, weight exp(−(j−1)/7) | same as AUF | `e10_decay_lr1e-4` = **Table 22 row** `T1_sweep_decay7_n8192_a32_e3` | `e10_decay_lr1e-3` (new) |
| canonical recipe point | Eq. 5, 25%, **16,384**, LR 1e-3, 6,144 updates | | | `e6_both` (= paper cell `T1_mse25_n16384_e3_lr0.001`) |

*Why "identical supervised positions" cannot be literal:* the token objectives' anchors are drawn inside the pinned
SpecForge sampler every step and their gradients reach the maps through every context position before each anchor;
reconstruction supervises fixed feature positions. Making them coincide would change an objective's code. The grid
therefore holds the *available* positions (same sequences) fixed, keeps each loss's paper-defined targets, and adds MSE32 so
that reconstruction is also compared at the token objectives' count and scope. MSE32 read from the dense cache uses the same
32 positions in the same order as the paper's MSE-32 run: the paper's `t1_sweep/mse_cache` kept the dense capture's 32
positions first in `selection_order`, seeded with the identical shuffle that `selected_load` applies when that field is
absent (`t1_sweep/prepare_mse.py`; for the first 4,096 records it re-computed the source features at those positions and
logged their difference from the dense capture).

### 3.3 E6: Eq. 5 ablation (1TGT W2), canonical recipe otherwise

Data 16,384, 25% positions, LR 1e-3, 6,144 updates, mse25 loop (canonical T1 fit path). Arms: `e6_both` (paper Eq. 5, the
original `Reconstruction.forward`; = the paper's canonical T1 fit cell, a reproduction), `e6_perstream` (mean per-stream
term only), `e6_fused` (fused-context term only). The single-term losses are the original expressions with the other term
removed and **no re-weighting** (Eq. 5 is a sum; AdamW is invariant to a constant loss scale except through ε and the
clip-at-1, which is disclosed). Training evidence for "stable training vs transfer": every micro-batch logs *both* terms
(the non-optimized one under `torch.no_grad`), every update logs the pre-clip gradient norm, and the fit audit reports the
final per-stream and fused errors at the 25% positions on rows 0-63 and rows 8192-8255 (both in-sample for the 16,384-example
E6 arms; rows 8192-8255 are held out for every 8,192-example E10b/E5 arm).

### 3.4 E5: hybrid reconstruction + λ·AUF (1TGT W1)

Loss = Eq. 5 reconstruction on the 25% positions (paper `Reconstruction`, FP32 with autocast off, exactly as in the MSE loop)
**+ λ ×** AUF on 32 anchors (paper wrapper + objective, under the loop's BF16 autocast, exactly as in the AUF loop), both on
the same five maps, same batch indices, same anchors RNG. Common setting of §3.2 at **LR 1e-3** (the reconstruction recipe's
LR: the hybrid is the reconstruction recipe plus an output term). **λ ∈ {0.1, 1}** (pre-registered; AUF as a light
regularizer vs equal weight; losses at init are ~7.9 (Eq. 5) and ~8.5 (AUF)). **Selection (dev only):** pooled τ of each
hybrid on 32 development prompts per task (rows[0::4] of each Table 1 T1 `*_development.json`, disjoint from the
confirmation cohorts and the fitting data; no paper recipe or hyperparameter choice used them — only two length-extreme dev
prompts appear in an EAGLE runtime diagnostic, `t1_eagle/evaluate.py`), geometric mean over the 4 tasks; larger
wins, < 1% relative difference → smaller λ (`select_lambda.py`, frozen in `data/e5_selection.json`). The selected λ is
evaluated on the confirmation prompts and reported next to λ = 0 (`e10_mse25_lr1e-3`) and AUF only (`e10_auf_lr1e-3`), which
share every other setting. The dev curve of both λ is also reported. The sequential MSE→AUF variant is **not** re-run:
the paper already has it (`dflash_mse_auf_20260914`, GSM8K 1.0445 vs 0.9422, Code 0.742 vs 0.832, Chat 0.844 vs 0.888) and it
changes the update budget, so it is not a cheap matched comparison.

### 3.5 Optional arms (separate flags; each decided before any of its own outputs exist)

| Flag | What | Expected GPU-h |
|---|---|---:|
| `optional_mse32_lr1e4_authorized` | MSE32 at LR 1e-4 (completes the MSE32 row of the grid) | 1.4 |
| `optional_e6_extra_passes_authorized` | timing passes 1 and 2 for all three E6 arms (all or none) | 5.3 |
| `optional_e5_second_lambda_authorized` | confirmation run of the non-selected λ (`SECOND_LAMBDA=1 submit_c4…`) | 0.9 |
| `optional_t4_e6_authorized` | E6 on **T4** (Llama-3.1-8B ← Qwen3-4B): per-stream-only and fused-only fits on E3's released mixed T4 data with the unchanged `fit_cross.py` (+ Eq. 5 variant); E3's own fit is the "both" arm; 1 pass + 1 native pass on the 4 canonical T4 cells. Requires E3's fit release. | 4.6 |

**E5 on T4 is not offered:** the hybrid's AUF term needs dense Llama target context and the cross-tokenizer token
objective (`t4/train.py` + a new dense T4 capture of E3's rollouts); E3 captured only 25% paired features. That is a new
data path, not a cheap arm.

### 3.6 Evaluation (unchanged canonical harness of every Table 3/4 cross-model cell)

`experiments/paper_expansion_20260919/evaluate.py` via `t1o_eval.py` (rebinds only `HERE`, `execution_guard`,
`source_hashes`, and — dev cohort only — `resolve_case`). Prompts: the paper's T1 Table 3/4 cohorts
`dflash_phase2_20260913/data/workloads/qwen/{math,gsm,code,chat}_confirmation.json` (128 each: MATH, GSM8K, LiveCodeBench,
UltraFeedback chat), canonical 2-prompt warmup, Transformers BF16 SDPA, greedy, seed 0, cap 2,048, natural EOS, source
embedding/head facade, CUDA-synchronised timer, timing pass in the contract. **Passes:** native 3 per task (same campaign,
node08); every mapped arm 1 (pass 0; the Table 22 / ablation convention); E6 optionally 3. 8-prompt bounded preflight for
every arm and native first (4 tasks per job).

**Metrics (fixed now).** τ = pooled emitted tokens per verification step incl. bonus (deterministic; **primary for every
between-arm comparison**, because all mapped checkpoints have the same folded architecture and per-step cost);
request TPS = mean over prompts of output tokens / seconds; ×native = arm request TPS ÷ mean native request TPS over the 3
native passes (same task, campaign, node); HM over tasks of ×native (Table 22's summary) and geometric-mean τ. Also cap
hits and outputs identical to native (informational). **Reporting:** every planned cell is reported; none is dropped,
repeated or replaced because of its value. An infrastructure failure (crash, node fault, extraction race, time limit) is
resubmitted with the identical script (all stages resume) and recorded in Amendments. A non-finite loss is a result
(reported as a training failure of that cell), not a reason to rerun. No setting is tuned on confirmation prompts.

### 3.7 Reproduction checks (informational, reported with the results; not gates)

| Our cell | Paper record | Check |
|---|---|---|
| `e6_both` | `T1_mse25_n16384_e3_lr0.001` (summary + phase2-harness records; Tables 3/4 three-fit means 7.99/6.23/4.76/2.89 τ) | first logged loss vs 7.913090; τ per task vs 7.984/6.242/4.739/2.887; export sha vs `0a910656…` (bit identity not expected under DDP nondeterminism) |
| `e10_mse25_lr1e-3` | `T1_mse25_n8192_e3_lr0.001` records (`paper/phase2/data`) | τ vs 7.973/6.204/4.690/2.802 |
| `e10_mse32_lr1e-3` | `T1_sweep_mse_n8192_a32_e3` | first loss 56.962; τ 7.763/5.979/4.455/2.618 |
| `e10_auf_lr1e-4` | Table 22 AUF row | first loss 8.497116; τ 6.892/5.677/2.346/1.767; ×native 0.884/0.911/0.385/0.558 |
| `e10_decay_lr1e-4` | Table 22 decaying-CE row | first loss 8.949359; τ 6.947/5.693/2.449/1.812; ×native 0.886/0.919/0.406/0.573 |

The paper's Table 22 records came from the older phase2 evaluator; it calls the same pinned upstream `dflash_generate` with
the same prompts (both harnesses give native τ 8.211/6.479/5.644/3.324), so τ is comparable across harnesses; ×native also
crosses timing campaigns. "Reproduced" = |Δτ| ≤ 0.05 on every task.

## 4. Reused code (unchanged; sha256 in `common_t1o.PINS`, re-checked by every job under the extraction lock)

| File | sha256 | Used by |
|---|---|---|
| `experiments/dflash_phase2_20260913/capture.py` | `e05eee64…` | S2 dense |
| `experiments/dflash_mse50_20260914/capture_phase2.py` / `sampling.py` | `3b1feead…` / `33bebd63…` | S2 half |
| `experiments/dflash_mse25_20260914/train.py` / `cache_view.py` / `sampling.py` / `manifest.json` | `b189ad92…` / `143806c6…` / `49f079cb…` / `7aff2edf…` | MSE25 arms (E6, E10b), hybrid's MSE view |
| `experiments/dflash_phase2_20260913/t1_sweep/train.py` | `5458c217…` (= `t1_sweep/provenance.json`) | AUF, decaying CE, MSE32, hybrid |
| `experiments/dflash_phase2_20260913/{common,data,interfaces,assets,runtime}.py` | `1f9e3d85…`, `c84ebe25…`, `92a297ad…`, `6693d0aa…`, `e2b769be…` | all |
| `experiments/dflash_phase2_20260913/configs/T1.json` / `setup/manifest.json` / `worker_bootstrap/sitecustomize.py` | `a4c4dead…` / `c16a0dc2…` / `36210401…` | all (config revision `d24623bd…`) |
| `experiments/dflash_auf32_20260912/objectives.py` | `0e148eeb…` | AUF |
| SpecForge `dflash_family_model.py` / `draft/dflash.py` | `92cee15b…` / `97af112a…` | AUF, decaying CE |
| `experiments/dflash_transformers_20260912/upstream/dflash/{model,benchmark}.py` | `f55b7fe0…` / `d19d3c16…` | evaluation |
| `experiments/paper_expansion_20260919/{evaluate,common}.py` | `ddc05c57…` / `65187d9d…` | evaluation |
| `experiments/paper_expansion_20260919/{fit_cross,cross_data}.py`, `configs/T4.json`, `t4/generation.py` | `14d87939…`, `bbf19094…`, `b590bea5…`, `1d636fa9…` | optional T4 arms |
| T1 prompt files (confirmation, development, warmup), T4 confirmation files | in `PINS` | evaluation |

**Package files.** `common_t1o.py` (arms, pins, gates) · `t1o_losses.py` (the only loss-level code: Eq. 5 variants, Hybrid,
term/grad-norm logs) · `s2_dense.py`, `s2_half.py` (capture wrappers) · `fit_phase2.py` (all T1 arms; rebinding table in
its docstring) · `fit_t4e6.py`, `build_t4_manifests.py` (optional T4) · `t1o_eval.py` · `node_check.py`, `audit_s2.py`,
`audit_fit.py`, `audit_eval.py`, `verify_contracts.py` (gates) · `release.py`, `select_lambda.py`, `aggregate.py` ·
`prepare_package.py` (references, token pins, `required_files.sha256`) · `make_jobs.py` → `jobs/` (168 scripts),
`submit_*.sh` (16), `plan.json`, `schedule.json` · `tests/test_cpu.py` · `reference/`, `data/`, `tests/fixtures/`.

## 5. Deviations from the paper's runs (all operational; none changes data, objective, positions, init, schedule or evaluation)

1. Outputs, gates and logs live in this package (`R`/`HERE`/`cache_root` rebinding); original trees are never written.
2. The capture route is the paper's original T1 route rather than the later canonical collector (reason in §2).
3. New cells are injected as copies of a paper cell with only `id`/`lr` (and a `rebuttal` block naming the arm, Eq. 5 mode
   or λ) changed; paper-cell arms see the original manifests byte-for-byte (`fit_phase2.py`, proved in `test_cpu.py` 6).
4. Instrumentation (term logs, gradient norms) adds detached computations only; `test_cpu.py` proves bit-identical loss and
   gradients for the paper Eq. 5.
5. `--mse-cache` (the loop's own Cache-root argument) points the token objectives at the S2 dense cache.
6. Python `/home/yashas.kotre/.venv` (moved from `~/opsd/.venv` on 2026-10-06; identical versions, checked by `node_check.py`).
7. Fresh native passes in this campaign (no reuse of September natives for ×native; the paper's are reported as a drift check).
8. CPU-only jobs: 2 CPUs, 15G, no GPU (u22 billing rule).

## 6. Budget (expected from recorded wall times; cap = GPUs × time limit = the reservation) — `schedule.json`

| Stage | Flag | Jobs | Expected GPU-h | Cap GPU-h | Basis |
|---|---|---:|---:|---:|---|
| A1 S2 preflight | `s2_preflight_authorized` | 1 CPU + 1 GPU + 1 CPU | 0.17 | 0.67 | 8-record captures |
| A2 S2 capture | `s2_capture_authorized` | 3 GPU + 1 CPU | 2.57 | 8.00 | dense 5,010 s; half 3,326 s (2 shards) |
| B1 fit preflight | `fit_preflight_authorized` | 1 × 2 GPU + CPU | 0.83 | 3.00 | 12 arms × 3 updates |
| B2 fits | `fit_authorized` | 12 × 2 GPU + 12 CPU | 11.03 | 29.33 | canonical 16k fit 1,494.6 s; AUF 8k 1,898.6 s; decay 8k 1,694.2 s; MSE32 8k 148 s; mse25 8k ≈ ½ of 16k; hybrid ≈ AUF + MSE25 |
| C1 eval preflight | `evaluation_preflight_authorized` | 13 GPU | 1.95 | 9.75 | 4 × 8 prompts + loads |
| C2 E5 dev | `evaluation_dev_authorized` | 8 GPU | 0.83 | 4.00 | 32 prompts |
| C3 full evaluation | `evaluation_authorized` | 52 GPU | 12.55 | 43.55 | paper per-pass seconds (native 408/207/490/1,034; mapped 411/210/566/1,150) scaled by Table 22 TPS ratios for token checkpoints |
| C4 E5 confirmation | `evaluation_authorized` | 4 GPU (selected λ) | 0.88 | 3.20 | |
| **Core total** | | | **≈ 30.8** | **≈ 101** | |
| Optional (all) | `optional_*` | | 11.2 | 42.4 | §3.5 |

Per study (expected, core): **S2 2.7**, **E10b 14.3** (fits 5.3, evaluations 8.6, preflights 0.4), **E6 6.0**, **E5 5.2**,
shared native passes 2.6 (plan: S2 5, E10 10, E6 9, E5 5 = 29). If E10b must fit in 10 GPU-h: drop `e10_mse25_lr1e-4`
(−1.5) and/or move the two LR-1e-4 token cells (exact Table 22 reproductions; −4.6) to optional and cite the paper's
records for them — decide before launch. Critical path ≈ 10 h of compute at 4 GPUs (A 2.3 h, B ≈ 3.2 h in 2 fit lanes, C ≈ 4 h
in 4 evaluation lanes) plus 6 manual gates. New node-scratch use ≈ 1.6 TB (13 TB free).

## 7. Shipping

**Code bundle (lead agent; the builder is not edited here).** Add to `TREES` in
`rebuttal/runs/node_stage_20261106/build_code_bundle.py`:

```python
    # t1_objectives_20261107: Table 22 / identity-retry loop, phase2 fit templates, code_hashes() file, mse25 cell manifest
    ('experiments/dflash_phase2_20260913/t1_sweep', 1, {'.py'}),
    ('experiments/dflash_phase2_20260913/setup', 1, {'.json'}),
    ('experiments/dflash_phase2_20260913/worker_bootstrap', 1, {'.py'}),
    ('experiments/dflash_mse25_20260914', 1, {'.json'}),
```

then `python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/t1_objectives_20261107`
(its IMPORT_CHECK imports `t1o_eval.py`). Everything else is already in `TREES` (phase2 depth-1 `.py`, configs, workloads,
t4, upstream DFlash, SpecForge, `dflash_auf32_20260912`, mse25/mse50 `.py`, paper_expansion). `test_cpu.py` 8 simulates exactly
this bundle (members, IMPORT_CHECK, `required_files.sha256`, `fit_phase2.setup` from the extracted tree) and shows the four
lines are necessary. The package is ~6 MB (reference records, token pins, 8 token fixtures). Upload as
`~/spec_decode/rebuttal/t1o/code_bundle.tar` (this package's own bundle path; jobs extract it under the shared lock).

**Turing layout.** `~/spec_decode/rebuttal/t1o/{code_bundle.tar, jobs/, submit_*.sh, submitted_*.txt}`; logs and audit
copies in `~/spec_decode/rebuttal/logs/t1o/`; node root `/tmp/yashas.kotre/spec_decode`, package outputs under
`rebuttal/runs/t1_objectives_20261107/{s2,runs,validation_fits,fits,preflight,preflight_eval,evaluations,audit,node_reports,provenance}`
(readable from the login node at `/scratch/node08/yashas.kotre/spec_decode/...`). `<copy>` below = an rsync of the small
JSON outputs (`audit/`, `s2/**/summary.json`, `s2/**/worker_*.json`, `runs/*/summary.json`, `preflight_eval/`,
`evaluations/`) to a local directory outside the repository.

## 8. Runbook (each step: user go-ahead → set ONE flag (append date + approval to `note`) → `prepare_package.py` →
`tests/test_cpu.py` → rebuild + upload bundle → verify its sha256 on Turing → submit → machine audit → manual review →
receipt). Nothing auto-advances.

| # | Flag | Submit | Gate |
|---|---|---|---|
| 0 | — | — | User approves §3 and §6 (and any trimming); reservation recorded in `turing_budget.json` by the lead; TREES lines added; check the 4-GPU share with E3/L1. |
| 1 | `s2_preflight_authorized` | `submit_a1_s2_preflight.sh` (node check → dense 8 + half 8 → audit) | **G1a** `audit/s2_preflight_audit.json` passed (fields, positions, paper per-id counts, exact dense/half slices, code map); read the 8 decoded trajectories; `release.py --stage s2_preflight <copy> --auditor … --note … --confirm-zero-unresolved-disagreements` (writes capture.py's and capture_phase2.py's gates) |
| 2 | `s2_capture_authorized` | `submit_a2_s2_capture.sh` (dense → 2 half shards → full audit) | **G1b** full audit passed for all 16,384 (every record's ids/positions/counts vs the paper; 64 exact slice/finiteness samples); `verify_contracts.py --stage s2 <copy>`; `release.py --stage s2_full …` |
| 3 | `fit_preflight_authorized` | `submit_b1_fit_preflight.sh` | **G2** `audit/fit_preflight_core.json` passed (cells = expected/paper cells, code map, exports, re-fold, one shared initial map, instrumentation counts); `release.py --stage fit_preflight --set core …` (per-arm fit gates + mse25 gate) |
| 4 | `fit_authorized` | `submit_b2_fit.sh` (2 lanes) | per fit: `audit/fit_full_<arm>.json` passed (+ diagnostics, reproduction rows); `verify_contracts.py --stage fit <copy>`; `release.py --stage fit_full --arm <arm> …` (receipt with export sha) |
| 5 | `evaluation_preflight_authorized` | `submit_c1_eval_preflight.sh` | **G3** `audit_eval.py <copy> --dry-run`, review samples / agreement with native; `verify_contracts.py --stage eval <copy>` must print CONTRACTS IDENTICAL…; then `audit_eval.py <copy> --auditor … --note … --confirm-zero-unresolved-disagreements [--e6-extra-passes] [--mse32-lr1e4] [--t4]` (stages every confirmation/dev release) |
| 6 | `evaluation_dev_authorized` and `evaluation_authorized` | `submit_c2_eval_dev.sh`, `submit_c3_eval_full.sh` | after C2: `select_lambda.py <copy> --reviewer …` → `data/e5_selection.json` (frozen); `prepare_package.py`; rebuild/upload |
| 7 | (same) | `submit_c4_e5_confirmation.sh` (reads the selection from the uploaded bundle) | — |
| 8 | — | — | `verify_contracts.py --stage eval <copy>`; `aggregate.py <copy>` → `results/summary.json`, `results/tables.md`; record sacct GPU-h in the ledger; experiment_logs entry; completion section here |

Optional stages (§3.5) use `submit_o*.sh` after their flag, in the same gate order as the core: `*_fit_preflight` →
`release.py --stage fit_preflight --set mse32|t4` → `*_fit` → `release.py --stage fit_full --arm …` → `*_eval_preflight` →
`audit_eval.py … --mse32-lr1e4|--t4` (existing receipts are kept, only new ones written) → `*_eval`. Optional fits also need
`fit_preflight_authorized`/`fit_authorized`; the T4 arms need E3's B2 fit release in the bundle (E3 is still running). If a chained job fails, its dependants stay pending
(`DependencyNeverSatisfied`): cancel them, fix only the infrastructure cause, resubmit the identical script, record it.
To run with fewer GPUs: `make_jobs.py --fit-lanes 1 --eval-lanes 2` and re-upload `jobs/`.

## 9. Verified locally (CPU) and on Turing (read-only)

* `tests/test_cpu.py`: **78/78** (`tests/cpu_test_result.json`): policy; pins + `prepare_package.py --check` +
  `required_files.sha256`; Eq. 5 'both' bit-identical to the paper forward (loss, gradient), single-term arms equal
  independent references; gradient-norm recorder transparent; Hybrid exactly rec + λ·AUF (value, gradient), shared maps
  enforced; `fit_phase2.setup()` for all 12 T1 arms (loops loaded from original paths with their pinned hashes, rebinding,
  the cell the unchanged loop builds = `audit_fit.expected_cell` and, for the 5 paper cells present locally, = the paper's
  own fit record; release gate refuses); evaluator translation/refusals, dev key derivation changes only
  `case.eval`/`case.cohort`/`eval_sha` (on a real paper T1 contract) and the expected cases equal the paper contracts;
  simulated bundle (members, the builder's IMPORT_CHECK, required files, `setup()` from the extracted tree; the four TREES
  lines are necessary); job rendering (`bash -n` on 168 + 16 scripts, limits, CPU-job resources, ≤ 4 GPUs); `audit_s2`
  end-to-end on 8 synthetic records built from the real first 8 trajectories (passes, incl. the paper's per-id half-capture
  counts; tampered record fails; release receipts chain and are never overwritten); `audit_fit` on a run shaped like the
  loop output (passes; a changed LR fails); `select_lambda` and `aggregate` on evaluations rebuilt from the paper's own T1
  runs (×native and pooled τ as defined).
* Records: Table 22 rows reproduce from the saved evaluations; the canonical T1 fit's trainer digest; the phase2 code map
  differs from the paper fits only by the two later-added T2 files; the two loops' shared lines (`diff`).
* Turing (read-only): all 16,384 token files re-hashed = pins; cohort sha `11f0feab…`; node08 has 13 TB free; the scratch
  caches are gone; the staged models' receipt lists the T1 hashes; the queue holds E3/L1 jobs (share the 4 GPUs).
* **Not verified on GPU** (their first execution is each stage's bounded preflight): the phase2 capture/loops under the
  current venv (they ran under identical versions in September), the hybrid's DDP step, evaluation.

## 10. Risks

* **E10b cost** exceeds the plan's E10 line (§6 lists trims to decide before launch).
* **Token objectives at LR 1e-3 with Xavier init** may train unstably; a non-finite loss stops that fit (the loop asserts
  finiteness) and is reported as that cell's result.
* **I/O**: dense fits read ~441 GB per epoch (8k), mse25 16k ~718 GB per epoch; two concurrent fits may run slower than the
  September single-fit times (limits are 2.5× and every loop resumes from its 128-step checkpoint).
* **Disk**: 1.6 TB new on node08 scratch; `node_check.py` requires ≥ 2.2 TB free.
* **Timing**: ×native from one mapped pass; τ (deterministic) is the primary comparison metric; E6 extra passes optional.
* **Shared GPUs**: E3 (capture now pending) and L1 (fits pending) are queued on node08; this package uses ≤ 4 GPUs only when
  run alone — re-render lanes to fit what is free.
* **Bundle**: the four TREES lines must be in the builder used for this package's bundle; `required_files.sha256` fails
  closed otherwise.

## Amendments

* **2026-11-08 (lead): optional arms authorized before any of their outputs existed.**
  - The user's standing instructions are: finish all of Phase 1, no scoping down, 250 GPU-h cap.
  - Authorized: `optional_mse32_lr1e4` (completes the strict loss-only grid at both LRs) and `optional_t4_e6` (plan row E6 is "T1 and T4"). Both were set in one bundle rebuild; each still runs through its own fit preflight and release.
  - `optional_e6_extra_passes` and `optional_e5_second_lambda` will be set with `evaluation_preflight_authorized`.
* **2026-11-08 (operational): release order for `e10_mse25_lr1e-3`.**
  - Its `fit_full` receipt was written about one minute before `verify_contracts.py --stage fit` covered it: that fit's run summary had not been synced, and the first diff printed "not present".
  - The re-run with the summary present printed "cell diff vs expected: none" and CONTRACTS IDENTICAL. The receipt stands; receipts are never overwritten.
* **2026-11-08 (operational): E5 λ selection and C4 duplicates.**
  - `select_lambda.py` on the C2 dev runs chose λ = 0.1: geometric-mean dev τ 5.03 vs 4.37 for λ = 1; frozen in `data/e5_selection.json`.
  - C4 was submitted for the selected λ (jobs 60975–60978). A following `SECOND_LAMBDA=1` run of the same script submitted both λ, including a second copy of the four λ = 0.1 jobs.
  - Those duplicates (60979, 60980, 60983, 60984) were cancelled while still pending, before producing any output. The λ = 1 confirmation jobs (60981, 60982, 60985, 60986) are unaffected.
* **2026-11-08 18:45 (operational, user request to use all 6 GPUs): T1 GSM8K evaluations moved to node09.**
  - When E3b finished, node09 was idle. **Every** pending T1 GSM8K job moved there as one block: C3 10 mapped + native passes 0–2, C4 both λ, O1, and O2 passes 1–2. None of them had started; no GSM8K C3/C4/O1/O2 output existed on node08.
  - So every GSM8K ×native ratio (mapped ÷ mean of its 3 native passes) is measured on a single node, as before. The paper's own T1 evaluations also ran on node09.
  - **Exports:** node08 scratch is not mounted on node09. The 13 released exports were relayed read-only from the login node through `~/spec_decode/rebuttal/t1o_relay09/` (`SHA256SUMS`), then copied to the identical node09 path by job 61241. sha256 was verified at both hops.
  - **Models:** the `rebuttal_stage_receipt.json` sha256 is identical on both nodes (`e4532661…`).
  - **Scheduling:** two dependency lanes (≤ 2 GPUs on node09). Native pass 0 runs first, pass 1 mid-lane, pass 2 late. The jobs are unchanged; only `NodeList` and `Dependency` were updated via `scontrol`.
  - T4 (O4) GSM8K jobs stay on node08. At aggregation, node09 outputs are fetched from `/scratch/node09/…` into the same copy (keys are unique).
* **2026-11-08 (operational): CPU-test state checks.** After launch, 15 of the 78 CPU tests fail on state alone, as expected (16 once the `e10_mse32_lr1e-4` fit gate exists):
  - flags no longer all false;
  - release gates no longer refuse, because releases exist;
  - receipts cannot be re-written;
  - the shared builder's TREES have since grown.

  No code changed.
