# L6: can a drafter LoRA handle a target replacement with a different hidden width? Pre-registered 2026-11-07, prepared and not launched

Plan row **L6** ([`../../plan.md`](../../plan.md) §3.3). Nothing has been submitted. Turing was used read-only (`ls`, `cat`,
`sha256sum`, `find`, `du`, `df`, `squeue`, one `python3` that only read JSON). Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. No file outside this folder was created or changed. The design
below was fixed before any L6 output existed; after the first submission §3 may not change (dated amendments only).

| Reviewer × point | Question |
|---|---|
| **aBh8 W1** (weak reject): "the comparison that matters is against simply LoRA-tuning the drafter … the frozen drafter property does not buy much" | When the target is replaced by a model of another hidden width, the drafter's fusion cannot read the new features, so some map is needed in front of it. Is a drafter LoRA behind the cheapest possible maps (untrained, or closed-form least squares) as good as RelaySpec's trained maps? |
| plan "A-W1 scope" | Same question on the paper's headline cross-model pair (Tables 3/4). |

## 1. What the paper used, and what exists now

* **Pair.** T1 = Qwen3-8B target (width 4,096) ← Qwen3-4B DFlash drafter (fusion `fc` reads 5 × 2,560). A drafter LoRA
  leaves `fc`'s input width unchanged, so it cannot be applied without a 4,096 → 2,560 projection per stream.
* **Paper cross-model recipe (RelaySpec arm).** The Table 3/4 T1 NuminaMath cells average three fits (original, subsets
  43/44) of five Xavier-initialised 2,560 × 4,096 maps trained with Eq. 5 (per-stream + fused-context normalized MSE) on the
  canonical 25 % prompt+response positions, 16,384 trajectories, 3 epochs = 6,144 updates, LR 1e-3
  (`dflash_mse25_20260914/train.py` = `paper_expansion_20260919/fit_cross.py` re-implementation). All three fits and all T1
  features were purged with the scratch. The `t1_objectives_20261107` package (t1o) regenerates the canonical cohort's
  features (S2, running: dense + half capture of the 16,384 saved trajectories) and refits the canonical cell (`e6_both`) and
  its 8,192-trajectory version (`e10_mse25_lr1e-3` = paper cell `T1_mse25_n8192_e3_lr0.001`).
* **Paper T1 output objective.** Table 22's AUF row `T1_sweep_auf_n8192_a32_e3`
  (`dflash_phase2_20260913/t1_sweep/train.py`): first 8,192 cohort trajectories, dense Qwen3-8B context, 32 anchors, 3 epochs
  = 3,072 updates, global batch 8, AdamW LR 1e-4 wd 0, clip 1, 5 % warmup + cosine, seed 42. t1o refits it (`e10_auf_lr1e-4`)
  and its LR-1e-3 twin (`e10_auf_lr1e-3`).
* **Paper least-squares solver.** `dflash_matched_domain_closed_form_20260924/regression.py` (record-balanced normalized
  weighted least squares per stream, FP64, eigen-pseudoinverse; the paper's closed-form column; its T4 contract is in
  `data/reference/`, code map identical to today's files).
* **Harness.** Every T1 cell of Tables 3/4 was produced by `paper_expansion_20260919/evaluate.py` (local contracts, e.g. MATH
  subset-43 `93117b5b…`): 128 prompts per task (MATH, GSM8K, LiveCodeBench, UltraFeedback chat), BF16 SDPA, greedy, cap 2,048.

### Why T1 only (T4 is not run)
1. A body LoRA cannot be trained by the reconstruction objective (§3.1), so the L6 arms need the output objective, i.e. a
   dense target context plus token supervision. For T1 this exists in the paper (Table 22 AUF loop) and t1o is regenerating
   exactly its data (S2 dense cache).
2. For T4 (Llama-3.1-8B ← Qwen3-4B) the only token-objective code is the co-author's cross-tokenizer surrogate
   (`dflash_phase2_20260913/t4/train.py`: Qwen source-token labels on Llama context via `handoff_transfer` alignment, a
   4,096-record Llama-generated cohort whose dense cache was purged). The canonical T4 cells are reconstruction fits; E3's
   mixed T4 collection stores only 25 % paired features (no dense Llama context, no alignments); the T4 NuminaMath features
   are not in the backup (`~/rebuttal_backup_20261006` excludes `collection/`/`capture/`). A faithful T4 arm therefore needs a
   new dense Llama capture + alignment + a recipe never used for the paper's T4 cells; plan §10 lists the T4 token objective
   as phase 2 requiring user approval.
3. T1 already carries the width change (4,096-wide target into a 2,560-wide drafter) and is the paper's headline cross-model
   pair. Cost: T1 ≈ 7 GPU-h (§7); T4 would need ≥ 1 day of engineering plus ≈ 10 GPU-h.

## 2. Data reuse (read-only)

| Asset | Owner | Use |
|---|---|---|
| S2 dense T1 cache `rebuttal/runs/t1_objectives_20261107/s2/dense/T1/<p2digest(id)>.pt` (first 8,192 records) | t1o (A2 running; release G1b) | AUF training data of the L6 fits (`--mse-cache`, the loop's own Cache root) |
| S2 half cache `…/s2/half/cache/prompt_response/T1/` | t1o | least-squares statistics at the canonical 25 % positions (paper reader `cross_data.pair_record`) |
| t1o `validation/s2_full_release.json` | t1o | data contract; bound into L6's own receipt `validation/t1o_s2_binding.json` (G1) |
| t1o cells `e6_both`, `e10_mse25_lr1e-3`, `e10_auf_lr1e-4`, `e10_auf_lr1e-3` + native 3 passes/task | t1o (B2/C3) | RelaySpec and maps-AUF reference cells and the ×native denominator (same harness, node08, same campaign) |
| `experiments/paper_expansion_20260919/manifests/T1_canonical.json` | paper | record list/order of the least-squares manifests |

No rollouts, captures or new prompts are generated by L6.

## 3. Pre-registered design

### 3.1 Objective for the LoRA arms (why AUF)
Eq. 5 (`interfaces.Reconstruction.forward`) is a function of the interface only: it compares `W_i h_t` with the source
features and `RMSNorm(F W h_t)` with `RMSNorm(F h_s)`; the drafter body never runs. With the projection frozen, every body
(LoRA) parameter has exactly zero gradient (proved on the paper's class, `test_cpu.py` T5). The arms are therefore trained
with the paper's T1 output objective: the Table 22 AUF recipe and loop, unchanged.

### 3.2 Arms (data: first 8,192 T1 NuminaMath trajectories = the Table 22 / E10b data)

| Arm | Projection in front of the frozen fusion | Trained | Recipe | Source |
|---|---|---|---|---|
| `xavier_r128_lr1e-4` | the maps' own seed-42 Xavier init (`interfaces.initial_maps`), **frozen** | body LoRA r128 (36,700,160) | Table 22 AUF loop, LR 1e-4, 3,072 updates | new (this package) |
| `lsq_r128_lr1e-4` | closed-form least squares (`regression.py` on the 25 % positions of the same 8,192 records), **frozen** | body LoRA r128 | same | new |
| `lsq_only` | the same least-squares projection, nothing else | — | — | new (solve only) |
| O1: `xavier_r128_lr1e-3`, `lsq_r128_lr1e-3` | as above | body LoRA r128 | same, LR 1e-3 | new, optional |
| RelaySpec, canonical | trained maps, Eq. 5, 16,384, LR 1e-3, 6,144 updates | maps (52.4 M) | paper cell `T1_mse25_n16384_e3_lr0.001` | t1o `e6_both` |
| RelaySpec, data-matched | trained maps, Eq. 5, first 8,192, LR 1e-3, 3,072 updates | maps | paper cell `T1_mse25_n8192_e3_lr0.001` | t1o `e10_mse25_lr1e-3` |
| maps + AUF (same objective as the LoRA arms) | trained maps, AUF, first 8,192, 3,072 updates | maps | Table 22 AUF row (1e-4) / twin (1e-3) | t1o `e10_auf_lr1e-4/1e-3` |

* Body LoRA = the paper's config (`assets.body_only` / `auf32 build('body_r128')`): r 128, alpha 256, dropout 0, bias none,
  q/k/v/o/gate/up/down in all 5 drafter layers, LoRA tensors in FP32 (`verify_contracts.py` S4).
* Everything else is the loop's code: source embedding/head, Online wrapper, pinned AUF objective, anchors
  (`42000 + rank·3000 + 2·step + micro`), seed-42 epoch shuffles, DDP 2 GPUs × 2 × accumulation 2, final checkpoint.
  The cell the loop builds equals the paper cell `T1_sweep_auf_n8192_a32_e3` except `id` (+ `recipe.lr` for O1) plus a
  `rebuttal` block naming the arm (`verify_contracts.py` S3).
* **O1 (LR grid) is decided by the lead before any L6 fit is submitted** and recorded as an amendment here. Without O1 both
  LoRA arms run at the paper LR 1e-4 (the Table 22 AUF LR and the paper's body-LoRA LR, Table 21).

### 3.3 Selection (O1 only)
For each projection, LR ∈ {1e-4, 1e-3} is selected on the 32-prompt development subsets (rows[0::4] of each T1
`*_development.json`, the t1o E5 dev protocol, never used for any paper choice): larger geometric-mean pooled τ over the 4
tasks; within 1 % (relative) → 1e-4 (`select_lr.py`). Only the selected LR per projection is evaluated on the confirmation
prompts; the full dev table is reported. No confirmation prompt is used for selection.

### 3.4 Evaluation
Canonical evaluator via `l6_eval.py` (rebinds HERE/execution_guard/source_hashes; resolve_case only for dev): the paper's
T1 Table 3/4 cohorts, 128 prompts each, canonical warmup, BF16 SDPA, greedy, seed 0, cap 2,048, node08. **One timing pass
(pass 0) per mapped checkpoint** (the Table 22/ablation convention; t1o uses the same). LoRA checkpoints are full drafter
files (35 LoRA-merged body weights + folded `fc`, keys of the released drafter file); `lsq_only` is the solver's own
`fc.weight` override, like every paper cross-model checkpoint.

### 3.5 Denominators and reference cells
×native uses t1o's three same-campaign native passes per task (same harness/contract except method/draft fields, node08). The
reference cells are t1o's pass-0 records. Fallbacks (separate flags, only if t1o's records are unavailable): L6 runs the
natives itself (`fallback_native_*`, +2.5 GPU-h) or evaluates t1o's released reference exports itself
(`fallback_reference`, +4.1 GPU-h). If t1o's fits never run, the RelaySpec arm is blocked (L6 does not refit t1o's cells).

### 3.6 Metrics and reading (fixed now)
τ = pooled acceptance length (paper `aggregate.metrics`; deterministic, primary); request TPS; ×native; HM over tasks of
×native; geometric-mean τ; cap hits. Per task, a LoRA arm **matches** a RelaySpec cell if |Δ×native| ≤ 0.02 and |Δτ| ≤ 2 %;
otherwise RelaySpec **leads** or **trails**. Primary comparison: each LoRA arm vs RelaySpec data-matched (`e10_mse25_lr1e-3`,
same 8,192 records and update count) and vs RelaySpec canonical (`e6_both`, the Table 3/4 recipe). Secondary: `lsq_only`
vs `lsq` + LoRA (what the LoRA adds on top of a fixed closed-form map) and maps-AUF vs frozen-projection + LoRA (same
objective, maps vs body as the trainable part). Every planned cell is reported; diverged fits (non-finite loss, the loop
asserts) are results, not reruns; infrastructure failures resume from `resume.pt`/result rows with the identical contract.

## 4. Code reuse (unchanged; SHA-256 in `common_l6.PINS`, checked by every wrapper and by `node_check.py` under the lock)

| Reused file | SHA-256 | Used by |
|---|---|---|
| `experiments/dflash_matched_domain_closed_form_20260924/regression.py` / `common.py` / `build_manifest.py` | `1401b03b…` / `4eb171c7…` / `cfc6473b…` (= paper closed-form contract code map) | `l6_solve.py` |
| `experiments/paper_expansion_20260919/cross_data.py`, `common.py`; `dflash_mse25_20260914/sampling.py`, `dflash_mse50_20260914/sampling.py` | `bbf19094…`, `65187d9d…`, `49f079cb…`, `33bebd63…` | 25 % reader of the solve |
| `experiments/dflash_phase2_20260913/t1_sweep/train.py` | `5458c217…` (= Table 22 AUF row) | `l6_fit.py` |
| phase2 `common/data/interfaces/assets/runtime.py`, `configs/T1.json`, `setup/manifest.json`, `worker_bootstrap/sitecustomize.py` | `1f9e3d85…`, `c84ebe25…`, `92a297ad…`, `6693d0aa…`, `e2b769be…`, `a4c4dead…`, `c16a0dc2…`, `36210401…` | fits |
| `dflash_auf32_20260912/objectives.py`, SpecForge `dflash_family_model.py` / `draft/dflash.py`, upstream `dflash/model.py` / `benchmark.py` | `0e148eeb…`, `92cee15b…`, `97af112a…`, `f55b7fe0…`, `d19d3c16…` | fits, evaluation |
| `experiments/paper_expansion_20260919/evaluate.py`, `aggregate.py` | `ddc05c57…`, `69a00fc2…` | `l6_eval.py`, metrics |
| T1 confirmation / development / warmup prompt files | in `PINS` (= paper `eval_sha`) | evaluation |
| `rebuttal/runs/l1_lora_sweep_20261107/export_index.py` (`compare()`, `gamma()`, A2 bound) | `534b3998…` | `l6_export_audit.py` (node copy from L1's bundle; pin checked) |

**How the paper code stays the paper's** (`verify_contracts.py`, output `audit/static_contract_diff.txt`):
* `regression.py`: exactly one source substitution, the output destination (`HERE` → `L6_OUT`); rebound names `guard` (policy)
  and `pair_record` (the paper's own `cross_data.pair_record` + regression's shape/finiteness checks). `__file__` stays the
  original, so the solve contract's code map is the paper's.
* `t1_sweep/train.py`: executed unchanged from its path; rebound `R`, `read` (template + `rebuttal` block), `release`
  (L6 gate), `load_training` (= original `load_training(c,'fivew','auf',32)` + `apply_arm`: lsq maps copied into `W`, `W`
  frozen, body LoRA injected, LoRA → FP32). The loop still writes its own `export/overrides.safetensors`; L6 adds the full
  drafter export `export/model.safetensors` after the loop returns (auf32 `export()` merge formula).
* `evaluate.py`: own `main()`; rebound HERE/execution_guard/source_hashes/resolve_case (dev only).

**Expected contract diffs.** Fits vs paper cell `T1_sweep_auf_n8192_a32_e3`: `id` (+`recipe.lr` O1) + `rebuttal`; phase2
`code_sha256` differs only in the two later-added T2 files (`finalize_t2.py`, `generate_t2.py`). Evaluations vs the paper T1
contract of the same task: `checkpoint_sha` (+ dev: `case.eval`, `case.cohort`, `eval_sha`) and code entries for five
never-imported paper_expansion files added/edited after September (`monitor_e2.py`, `restore_t4_native.py`,
`restore_t4_target.py`, `test_timing.py`, `timing_matrix.py`) plus `l6/l6_eval.py`, `l6/common_l6.py`. Solve vs paper
closed-form contract: only `pair`, `domain`, `manifest_sha256`, `records`.

## 5. Deviations (none changes an objective, position set, schedule, init, prompt, generation, capture or evaluator)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | The LoRA arms use AUF, not Eq. 5 | Eq. 5 gives a frozen-projection body LoRA zero gradient (§3.1) | The arms use the paper's own T1 output-objective recipe (Table 22) |
| D2 | 8,192 trajectories, 3,072 updates for the LoRA arms (canonical RelaySpec: 16,384, 6,144) | Table 22 AUF recipe; budget | The data-matched RelaySpec cell (`e10_mse25_lr1e-3`) has the same records and update count |
| D3 | Least squares reads the canonical 25 % positions through `cross_data.pair_record` (the reader `fit_cross.py` uses for `T1_canonical`) instead of the closed-form reader | the T1 canonical data exist only as half-cache records | Same positions/features; checked on synthetic records (T4) |
| D4 | The least-squares projection is solved on NuminaMath (the closed-form column used same-domain chat/code cohorts) | L6's data are the T1 NuminaMath records | Same solver and objective |
| D5 | One timing pass per mapped checkpoint | Table 22/ablation convention, budget | τ is deterministic and primary; ±0.02 band for ×native |
| D6 | Reference cells and natives come from t1o | they are the same harness/node/campaign | contract equality checked by `aggregate.py`; fallbacks pre-registered |
| D7 | T4 not run | §1 "Why T1 only" | stated as a limitation in the reply |

## 6. Runbook (each gate passes before the next submission; the user sets one flag at a time)

**G0 local (done).** `python3 -B l6_manifest.py --check` → MANIFESTS_OK; `python3 -B test_cpu.py` → 10/10
(`audit/cpu_tests.json`); `python3 -B verify_contracts.py` → STATIC_CONTRACTS_OK; `python3 -B make_jobs.py --stage all`.

**Before G1.** (1) Lead decides O1 → amendment here (+ `o1_lr_grid_authorized`). (2) Reserve GPU-h in `turing_budget.json`.
(3) Add to `TREES` in `rebuttal/runs/node_stage_20261106/build_code_bundle.py` (the only addition; everything else is already
there): `('experiments/dflash_matched_domain_closed_form_20260924', 1, {'.py'}),`. (4) Build and copy:
`python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l6_crossmodel_lora_20261107` then
`scp …/dist/code_bundle.tar turing:~/spec_decode/rebuttal/l6_code_bundle.tar` (repeat after every gate, releases live in
`validation/`). (5) Copy `jobs/` to `~/spec_decode/rebuttal/l6/`. (6) Check `squeue -u yashas.kotre`; submit with
`AFTER=<jobid>` so that L6 + other packages never exceed 4 GPUs.

**Dependency.** t1o gate G1b (S2 full release) must have passed and t1o's `validation/s2_full_release.json` be in the local
repo. Then `python3 -B audit.py --stage bind --auditor … --note … --confirm` → `validation/t1o_s2_binding.json`.

**G1 preflights** (`solve_preflight_authorized`, `fit_preflight_authorized`, `eval_preflight_authorized`):
`bash jobs/submit_preflight.sh` (solve 16 records → lsq fit preflight; xavier fit preflight; CPU audits; evaluation
preflights of the xavier LoRA export and the lsq_only export, 8 prompts × 4 tasks). Fetch a copy (below), then
`audit.py --stage preflight <copy>` (dry run), `verify_contracts.py <copy>`, manual review of the 64 preflight rows, then
`audit.py --stage preflight <copy> --auditor … --note … --confirm` → `solve_release.json`, xavier `fit_*_release.json`,
`eval_templates.json`.

**G2 solve + xavier fits** (`solve_authorized`, `fit_authorized`): `submit_solve.sh` and `submit_fit_xavier.sh` (≤ 3 GPUs).
`audit.py --stage solve <copy> --confirm …` → lsq `fit_*_release.json` (bound to the solve's interface/export SHA-256) and the
lsq_only evaluation releases. `submit_fit_lsq.sh`. After each fit: `audit.py --stage fit <copy> --arm <arm> --confirm …` →
evaluation releases.

**G3 dev (O1 only)** (`eval_dev_authorized`): `make_jobs.py --stage dev --o1`, submit; `select_lr.py <copy> --reviewer …`
→ `data/lr_selection.json` (frozen); `make_jobs.py --stage eval --o1`.

**G4 confirmation** (`eval_authorized`): `submit_eval.sh` (12 runs: lsq_only + 2 LoRA arms × 4 tasks).

**G5 aggregate** (after t1o's C3 natives and reference cells exist): `python3 -B aggregate.py <copy> <t1o copy>` →
`results.md`, `results.json`; `verify_contracts.py <copy>`. If t1o's records are missing: fallback stages (§3.5).

**Fetching a node copy** (read-only, from the laptop):
```
R=yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l6_crossmodel_lora_20261107/
rsync -a --exclude '*.safetensors' --exclude 'resume.pt' --exclude 'parameters.pt' --exclude 'interface.pt' --exclude 'stream_*.pt' "$R" <copy>/
```
For G5 also fetch t1o's `evaluations/` and the four reference exports `runs/<cell>/export/overrides.safetensors`.

## 7. GPU-hour estimate (expected from recorded durations; envelope = GPUs × time limit)

Unit costs: Table 22 AUF fit 1,898.6 s on 2 GPUs (t1o estimate 33 min incl. setup; +2 min for LoRA/export); paper T4 closed-form
solve 1,067 s at 3.0 M positions (T1 8,192: 2.70 M positions); paper T1 seconds per pass native 408/207/490/1,034 and mapped
411/210/566/1,150 (MATH/GSM8K/Code/Chat); AUF-like checkpoints at Table 22 AUF speed (t1o estimates 11/7/24/34 min); +1.2 min
load per run.

| Stage | Jobs | Expected GPU-h | Envelope GPU-h |
|---|---:|---:|---:|
| preflight (solve 16, 2 fit preflights, 3 CPU audits, 2 × 4-task evaluation preflights) | 8 | 0.97 | 3.0 |
| solve (+ CPU audit) | 2 | 0.42 | 1.25 |
| xavier fit (+ CPU audit) | 2 | 1.17 | 3.0 |
| lsq fit (+ CPU audit) | 2 | 1.17 | 3.0 |
| confirmation (lsq_only + 2 LoRA arms × 4 tasks) | 12 | 3.29 | 11.75 |
| **Core total** | 26 | **≈ 7.0** (plan: 9) | 22.0 |
| O1: two LR-1e-3 fits + 16 dev runs | +20 | +3.9 | +13.3 |
| Fallback natives (preflight + 3 passes × 4) / references (4 × 4) | | +2.5 / +4.1 | +12.3 / +15.7 |

Wall time ≈ 3 h of compute in 2 fit lanes + 4 evaluation lanes, plus four manual gaps. New scratch ≈ 20 GB (exports).

## 8. Risks
1. **Dependency on t1o.** L6 needs t1o's S2 release; its reference cells and natives come from t1o's B2/C3 stages. Fallbacks
   cover the evaluations, not t1o's fits.
2. **Xavier + LoRA may be very slow at evaluation** (a random frozen projection): a ×native of 0.3 would make chat ≈ 60 min
   (limit 85); evaluations resume from their rows.
3. **I/O.** The AUF loop reads ≈ 440 GB per epoch from the dense cache; concurrent t1o fits can slow it (limits 2.6×; resume
   every 128 updates).
4. **LoRA at LR 1e-3 may diverge** (O1). A non-finite loss stops the loop; reported as the result of that cell.
5. **Bundle.** The one TREES line is required (`test_cpu.py` T2 shows it is necessary); L1's `export_index.py` must be present
   on node08 (it is, from L1's bundle; the pin is checked).

## 9. Pending Turing checks (VPN down at the end of preparation; run read-only when access returns)
Done before the outage: node08 holds the staged Qwen3-8B/4B models and `rebuttal_stage_receipt.json`; t1o's S2 dense capture
was running (6,256 / 16,384 records, half cache not started); `~/rebuttal_backup_20261006` has no T4/T1 NuminaMath features
(its filter excludes `collection/`, `capture/`), the paper T4 closed-form contract/summary were copied to `data/reference/`;
13 TB free on node08.
1. t1o S2 status: `ls …/rebuttal/runs/t1_objectives_20261107/s2/dense/T1 | wc -l` (16,384) and `…/s2/half/cache/prompt_response/T1 | wc -l`;
   t1o's `validation/s2_full_release.json` exists locally (G1b) before L6 G1.
2. One half-cache record's keys (format read by `cross_data.pair_record`): `/home/yashas.kotre/.venv/bin/python -c "import torch;
   r=torch.load('<half record>', mmap=True, weights_only=True); print(sorted(r), r['fraction'], r['segment'])"` → id, segment
   `prompt_response`, fraction 0.5, token_hash, prompt_length, sequence_length, positions, paired_target, paired_source.
3. `sha256sum /scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/export_index.py` → `534b3998…`.
4. `sha256sum /home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json` → `11f0feab…` (node_check also verifies that its
   first 8,192 IDs equal `manifests/T1_numina8192_ls.json`).
5. Before G5: t1o C3 natives and the four reference cells exist (`…/t1_objectives_20261107/evaluations/`), else use the fallbacks.

## Files
| Path | Role |
|---|---|
| `common_l6.py`, `execution_policy.json` | constants, arms, pins, gates, contracts; policy (all false) |
| `l6_manifest.py` → `manifests/` | the two least-squares manifests (8,192 records; 16 for the preflight) |
| `l6_solve.py`, `l6_fit.py`, `l6_eval.py` | wrappers (solver, Table 22 loop, canonical evaluator) |
| `l6_export_audit.py`, `node_check.py` | node-side CPU audits (FP64 export/solve checks) and prerequisites |
| `audit.py`, `verify_contracts.py`, `select_lr.py`, `aggregate.py` | gates/releases, contract diff, O1 selection, results |
| `make_jobs.py` → `jobs/<stage>/*.sbatch`, `jobs/submit_<stage>.sh`, `jobs/schedule_<stage>.json` | rendering only |
| `test_cpu.py`, `audit/cpu_tests.json`, `audit/static_contract_diff.txt` | CPU tests and static contract diff |
| `data/reference/` | paper closed-form contract/summary (T4 chat, fetched read-only from the backup) |

## Amendments
None.

### Amendment A1 (2026-11-07, lead decision before any L6 fit): O1 = YES
L1's tuned results show drafter LoRA's dev-selected LR is mostly 1e-3 (the top of the grid), while the paper's single LR is
1e-4. To keep the LoRA arms from being under-tuned, both LoRA arms are also fitted at LR 1e-3 and the LR is selected on
the dev split by τ (§3.3). Flag `o1_lr_grid_authorized` set. Priority: aBh8 is the user's top reviewer; L6 runs first
on node08 after the L1b/L4/L5 jobs, within the account's GPU limit.

### Amendment A2 (2026-11-08, before any confirmation evaluation)
User priority: reviewer aBh8 first. t1o's natives and reference cells are hours away (t1o B2/C3 run after the aBh8 work),
so the `fallback_native` flag is used: L6 measures the 3 native passes per task itself in the same campaign as its
confirmation runs (+2.5 GPU-h). The RelaySpec reference cells still come from t1o when its C3 stage finishes (or from
`fallback_reference` if t1o is delayed further); until then the reply cites the paper's T1 maps cells as context only.
Dev selection (data/lr_selection.json): xavier → LR 1e-3, lsq → LR 1e-4.
Operational note (2026-11-08): the first confirmation render omitted `--o1`, so the xavier arm was queued at LR 1e-4
instead of its dev-selected 1e-3. The four xavier_r128_lr1e-4 confirmation jobs were cancelled (one had run ~2.5 min; its
output is not used) and the stage re-rendered with `--o1`; lsq (selected 1e-4) and lsq_only jobs were already correct.
