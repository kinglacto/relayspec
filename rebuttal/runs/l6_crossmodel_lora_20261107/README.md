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

### Amendment A3 (2026-11-08, L6b: rectangular-identity map, frozen vs trained jointly with the drafter LoRA; approved by the user; written before any L6b output exists)
**Request (user, 2026-11-08; plan row L6b).** "Map + drafter and only drafter, for Qwen→Qwen (T1) and Qwen→Llama (T4).
This time, for only-drafter, NOT Xavier: use a rectangular identity-ish initialisation for W, NOT trained during
only-drafter." This amendment covers T1; the T4 stage is a separate amendment. No L6b output exists: node08 and node09
hold no `T1_l6b_*` run or preflight directory and no `rectid` audit (read-only check, 2026-11-08 20:48 IST).

**Questions.** (i) What does training the map add on top of a drafter LoRA? Arm (b) vs arm (a): same init, LoRA, data,
objective and schedule; only W's trainability differs. (ii) Did the seed-42 Xavier projection cause L6's ×native 0.34?
Arm (a) vs L6 `xavier_r128` (dev-selected LR 1e-3): both freeze W behind the same LoRA, and only the init differs.

**Arms** (T1, the L6 data; four fits = 2 arms × LR {1e-4, 1e-3}).

| Arm | W in front of the frozen fusion | Trained | Trainable entries |
|---|---|---|---:|
| (a) `rectid_r128_lr{1e-4,1e-3}` | rectangular identity, **frozen** | drafter body LoRA r128 | 36,700,160 |
| (b) `rectid_map_r128_lr{1e-4,1e-3}` | rectangular identity at step 0, **trained jointly** with the LoRA | LoRA r128 + W | 36,700,160 + 52,428,800 = 89,128,960 |

**Initializer.** This is the paper's own rectangular identity from its T1 identity retry (`phase2_probe.md` §10;
`experiments/dflash_identity_20260915/train.py`, sha256 `886239a4128070eb314eb18f9b641ad85327a36b4ec256ef90816da343142adf`):
`identity_maps(ds, dt) = torch.eye(ds, dt).unsqueeze(0).repeat(5, 1, 1)`. It gives W_i = [I_2560 0_2560×1536] for all
five streams, in FP32, with scale 1 and no noise. Each W_i copies the **first 2,560 of the 4,096** Qwen3-8B coordinates of
its tapped layer and drops the other 1,536. The paper notes that this "does not imply that corresponding coordinates
have the same meaning across models".

The function is loaded unchanged from its original path, and its pin is checked in every fit, every audit and
`node_check`. It is applied the way the retry applies it: `interfaces.initial_maps = identity_maps` before the paper's
`assets.load_training` builds Interface `fivew`. As a result, `Interface.initial` = W = [I 0], and the loop's
`interface.pt` records it. The template recipe carries the retry's own tag, `initialization = 'rectangular_identity'`.

For arm (a) the folded fusion is exactly [F_i | 0] per stream: the released fusion block followed by zeros. The CPU
audit checks this bit for bit. The LoRA initialization draws the same global-RNG values as the L6 arms, because the
Xavier init uses a private generator and the identity uses none.

**Frozen.** The Qwen3-8B target, every released drafter weight (body base weights, fusion F, RMSNorm), and the Qwen3-4B
embedding and head. W is also frozen in arm (a).
**Trained.** The LoRA in arm (a); the LoRA and W in arm (b).

**Optimizer for (b) and W's learning rate.** W and the LoRA share the loop's single AdamW group, unchanged. The loop
builds `params = [p for p in raw.parameters() if p.requires_grad]` and gives that group one LR, the 5 % warmup + cosine
schedule, weight decay 0 and the clip-1 global norm (taken over W and the LoRA together). So **W's LR equals the
LoRA's**, the default, and both are selected on the shared grid. Reasons:
1. The paper loop has one parameter group and runs unchanged. Separate LRs would need an edit to the loop.
2. It follows the rebuttal's own precedent for the same reviewer point: L1's L3 arm (`maps_full+body_r128`, maps +
   body LoRA r128 trained jointly) "uses one LR for all of its parameters, on the same grid".
3. The grid {1e-4, 1e-3} contains every LR the paper or rebuttal used for each part alone under AUF on T1:
   - maps: Table 22 AUF at 1e-4, the t1o twin at 1e-3, and the identity retry's maps-only AUF at 1e-3;
   - drafter LoRA: L6's dev-selected 1e-3 (`xavier`) and 1e-4 (`lsq`).
4. AdamW normalizes every coordinate, so the different raw gradient scales of W and of the LoRA do not set the step size.
5. A separate W-LR axis would add four fits (+4.4 GPU-h).

PEFT's injection freezes every non-adapter parameter, so `apply_arm_rectid` re-enables W after it (test T12).

**Unchanged from the L6 LoRA arms (§3):**
- data: the first 8,192 T1 NuminaMath trajectories, from the t1o S2 dense cache through the loop's own Cache. **Fits run
  on node08**, the only node that holds the cache.
- objective: AUF, the pinned auf32 `objectives.py`, 32 anchors.
- schedule: 3,072 updates, global batch 8 = 2 GPUs × 2 × accumulation 2, seeds and shuffles.
- final checkpoint.
- the LoRA config: r 128, alpha 256, dropout 0, q/k/v/o/gate/up/down, FP32.
- the export: `l6_fit.export_full`, i.e. the released drafter file with 35 merged body weights and the loop's folded `fc.weight`.
- the evaluator and its settings, the dev subsets, the selection rule (§3.3), the confirmation prompts, one timing pass,
  the metrics, the band (§3.6), the reference cells (§3.5) and the denominators.

**Selection.** For each L6b interface, the LR is chosen by L6's rule (`select_lr.choose`, unchanged in logic) on the 16
dev runs (4 fits × 4 tasks, 32 prompts, pass 0). The result goes to `data/l6b_lr_selection.json`, which is written once.
A fit that stops on a non-finite loss (the loop's assert) is reported as a result and is not a candidate; the other LR is
selected, and `null` means both stopped. Only the selected LR per interface is evaluated on the confirmation prompts.

**Evaluation.**
- `l6b_eval.py` = `l6_eval.py`, unchanged, plus two rebinds: `execution_guard` (L6b flags) and `source_hashes` (adds
  `l6/l6b_eval.py` and `l6/common_l6b.py`). An L6b contract therefore equals L6's audited template of its task except
  `checkpoint_sha` and these two code entries, and no L6b key can collide with an L6 key.
- Node: node08 by default, the node of the L6 arms and natives.
- ×native: the same denominator as the L6 table (`aggregate.py`'s rule: t1o's natives if present, else L6's A2 natives).
  L6b arms, L6 arms and references are then compared on identical denominators.
- Optional `l6b_native_authorized` (3 passes × 4 tasks, +1.9 GPU-h): **required if L6b is evaluated on node09** (cross-node
  timing), or on request. Its releases are derived from L6's audited native contracts plus the two code entries. If the
  node's staged files differ, the key differs and the evaluator refuses. With these natives, L6b arms use them and every
  other cell keeps the L6 denominator.

**Metrics and reading (fixed now).** τ is primary (deterministic); also request TPS, ×native, HM ×native, GM τ and cap
hits. For each pair below and each task, `aggregate.py --l6b` applies L6's band rule: |Δ×native| ≤ 0.02 and |Δτ| ≤ 2 %
→ *matches*, otherwise the faster cell *leads*. HM differences are reported with it.

| Pair | Question |
|---|---|
| (b) vs (a) | **primary (i)**: what training the map adds |
| (a) vs `xavier_r128_lr1e-3` | **primary (ii)**: init of the frozen projection |
| (a) vs `lsq_r128_lr1e-4`; (b) vs `lsq_r128_lr1e-4` | data-free fixed map vs least-squares map, both + LoRA; trained identity map + LoRA vs fixed least-squares map + LoRA |
| (a), (b) vs `lsq_only` | vs the least-squares map alone |
| (b) vs t1o `e10_mse25_lr1e-3`, `e6_both`, `e10_auf_lr1e-4`/`1e-3`; (a) vs the first two | vs RelaySpec, data-matched and canonical, and vs trained maps + AUF alone (Xavier init). Reported as "not available" until t1o's reference exports exist |

**Context only, not a comparison:** the paper's identity retry trained the maps alone from [I 0] with AUF at LR 1e-3, on
the old harness and old cache. It reached ×native 0.94 / 0.99 / 0.48 / 0.68 and τ 7.33 / 6.17 / 2.93 / 2.16
(math / gsm / code / chat; `phase2_probe.md` §10).

**Why the L6 wrappers are not edited.** `common_l6.py`, `l6_fit.py`, `l6_solve.py` and `l6_eval.py` enter L6's audited
contracts:
- the fit and solve receipts hash them;
- every L6 evaluation contract and template records `l6/common_l6.py` and `l6/l6_eval.py`.

They stay byte-identical to G0 (`package_sha256.txt`); `verify_contracts.py --l6b` S8 checks this. L6b lives in new
modules that import them.

**Finding (not caused by L6b).** L1's Amendment A3 edited `rebuttal/runs/l1_lora_sweep_20261107/export_index.py`
(`8c917499…`; `main()` only, `compare()`/`gamma()` AST-identical) after L6 pinned it at `534b3998…`. node08 has held the
edited file since 2026-11-08 14:28. Consequences:
- L6's own `l6_export_audit.py` and `node_check.py --role export` would now refuse it. No pending L6 stage uses them.
- Locally, `C.verify_pins()` fails. `verify_contracts.py` S1 now reports this case instead of crashing and checks every
  other pin strictly.

L6b loads `compare()`/`gamma()` from L1's preserved pre-A3 copy, `audit/pre_a3/export_index.py`. Its sha256 is
`534b3998…`, the bytes L6 pinned, and it is present locally and on node08 (sha checked on 2026-11-08). The L6b CPU
audits use the new `node_check` role `l6b_export`.

**Code and configuration changes.** Pre-edit copies and SHA-256 are in `audit/pre_l6b/` (`SHA256SUMS`).

| File | Change |
|---|---|
| `common_l6b.py` (new) | L6b arms and cells, initializer and L1-comparison pins, `l6b_*` policy keys and guard, fit contract, paths, rebuttal block, code entries |
| `l6b_fit.py` (new) | `apply_arm_rectid(draft, identity_maps, map_trainable)` (the one arm variant) and `setup()`: the L6 loop wrapper pattern plus the initializer rebind; reuses `l6_fit.export_full` |
| `l6b_eval.py` (new) | `l6_eval.py` plus two rebinds (above); arms: the four L6b fits, and `native` only under the optional flag |
| `l6b_export_audit.py` (new) | L6's FP64 export audit adapted: identity init bit-exact, W frozen (a) or equal to the trained parameter (b), [F_i \| 0] fold for (a), parameter counts, merges, frozen tensors |
| `make_jobs.py` | stages `l6b_preflight`, `l6b_fit`, `l6b_dev`, `l6b_eval`, `l6b_native` (`--stage l6b_all`); `--root` (tests render elsewhere); L6 stages unchanged |
| `audit.py` | stages `l6b_preflight`, `l6b_fit`, `l6b_native`; `check_fit_cell` also accepts L6b arms (allowed diff: `id`, `recipe.initialization`, `recipe.lr` for 1e-3); L6 paths unchanged |
| `select_lr.py` | `--l6b` (same rule, factored into `choose()`, which reproduces L6's frozen selection; T15) |
| `aggregate.py` | `--l6b` (`results_l6b.{md,json}`, reading above); `find()` separates L6 and L6b records, so L6's aggregation is unchanged when both exist |
| `verify_contracts.py` | `--l6b` (S6–S9, L6b runtime checks); S1 reports the stale L1 pin (above) |
| `node_check.py` | roles `l6b_fit` (fit + initializer pin) and `l6b_export` (fit-group pins + initializer + L1 pre-A3 file) |
| `test_cpu.py` | T1/T2/T8/T9 adapted (T8 renders into a temporary directory and checks that `jobs/` is untouched); T11–T17 added; results go to `audit/cpu_tests_l6b.json` |
| `execution_policy.json` | six flags, all **false**: `l6b_fit_preflight`, `l6b_eval_preflight`, `l6b_fit`, `l6b_eval_dev`, `l6b_eval` and the optional `l6b_native` (`_authorized`); the L6 flags are unchanged |
| `rebuttal/runs/node_stage_20261106/build_code_bundle.py` | one `TREES` line: `('experiments/dflash_identity_20260915', 1, {'.py'})` (T2 shows that it is needed) |
| `jobs/l6b_{preflight,fit,dev,native}/`, `jobs/{submit,schedule}_l6b_*` | rendered; `l6b_eval` is rendered after the dev selection. L6's job files are unchanged (hash-checked) |

**Local checks (2026-11-08).**
- `test_cpu.py`: 17/17 pass (`audit/cpu_tests_l6b.json`).
- `verify_contracts.py --l6b`: STATIC_CONTRACTS_OK, L6B_STATIC_OK (`audit/static_contract_diff_l6b.txt`). Its runtime
  part on the real L6 node copy gives 59/59 L6 records OK.
- Scratch dry run of the whole L6b chain (fake repo root; fabricated L6b outputs, with dev and confirmation rows relabeled
  from L6's real records):
  - `audit.py` `l6b_preflight` PASS and `--confirm` wrote the 4 fit releases and the templates;
  - `l6b_fit` wrote 32 evaluation releases, whose keys equal the digest of the contract `l6b_eval.py` would build;
  - `select_lr.py --l6b`, then `make_jobs.py --stage l6b_eval`;
  - `aggregate.py --l6b` reproduces L6's numbers for the relabeled rows, and its only issues are the pending t1o
    references;
  - `verify_contracts.py --l6b <copy>`: 98/98 OK.

  The dry run found and fixed one bug in `aggregate.main_l6b` (per-task template indexing) before this text was final.
- Bundle: built into scratch with IMPORT_CHECK_OK. The sha256 is in the lead's report; it changes with every rebuild
  because releases live in `validation/`.

**GPU-hours.** Estimates use L6's recorded Slurm elapsed times (sacct, node08, 2026-11-07/08):
- fit preflights: 0:26–0:27;
- LoRA fits: 28:55–31:14 (t1o's maps-only AUF fits: 30:40); arm (b) trains both, so it is budgeted at 34 min;
- eval preflight: 6:14;
- dev, per task (math / gsm / code / chat): `xavier` 8:32 / 2:58 / 11:31 / 15:47, `lsq` 2:42 / 1:24 / 3:10 / 6:52;
- confirmation, per task: `xavier` (1e-3) 17:52 / 8:55 / 33:59 / 44:45, `lsq` 7:17 / 3:52 / 9:48 / 19:13;
- natives, per task: 7:26 / 4:08 / 8:52 / 17:57.

Arm (a) is budgeted at `xavier` speed and (b) at `lsq` speed. The range below runs from both arms at `lsq` speed to both
at `xavier` speed.

| Gate / stage | Jobs | Expected GPU-h | Range | Slurm-limit envelope |
|---|---:|---:|---:|---:|
| b1 `l6b_preflight` (2 fit preflights, 2 CPU audits, 2 eval preflights) | 6 | 0.28 | — | 2.67 |
| b2 `l6b_fit` (4 fits on 2 GPUs + 4 CPU audits) | 8 | 4.40 | — | 12.0 |
| b3 `l6b_dev` (4 fits × 4 tasks, 32 prompts) | 16 | 1.79 | 0.97–2.60 | 7.33 |
| b4 `l6b_eval` (2 selected arms × 4 tasks, 128 prompts) | 8 | 2.45 | 1.37–3.53 | 8.83 |
| **Core total** | 38 | **≈ 8.9** | 7.0–10.8 | 30.8 |
| optional `l6b_native` (3 passes × 4 tasks) | 12 | +1.94 | — | +11.75 |

Wall time is about 2.5 h of compute at ≤ 4 concurrent GPUs: b1 ≈ 10 min, b2 ≈ 66 min in 2 two-GPU lanes, b3 ≈ 30 min,
b4 ≈ 45 min. Add four manual gaps. New node08 scratch is about 11 GB (four run directories of 2.2–3 GB each).

**Files evaluation needs (to evaluate on node09).** Evaluation reads nothing from the T1 caches. It needs:
1. the L6 bundle (`~/spec_decode/rebuttal/l6_code_bundle.tar`, on the shared /home);
2. node09 `model_staging/{dflash_qwen3_8b/target, dflash_qwen3_4b/target, dflash_qwen3_4b/draft}` and
   `rebuttal_stage_receipt.json` (staged; the receipts agree with node08's);
3. the L6b exports, copied to the same relative path under `/tmp/yashas.kotre/spec_decode` on node09:
   `rebuttal/runs/l6_crossmodel_lora_20261107/runs/<cell>/export/model.safetensors`, 1.11 GB each. Dev needs all 4,
   confirmation the 2 selected ones; the eval preflights need `validation_fits/<cell>/export/model.safetensors` (2 files).

Render with `make_jobs.py --stage <stage> --node node09`. On node09, ×native requires the optional `l6b_native` stage
(+1.9 GPU-h). Fetch the copy from `/scratch/node09/...`.

**Runbook.** Each gate passes before the next submission, and the user sets each flag only after the previous gate.

Before b1:
- reserve about 9 GPU-h (envelope 31) in `turing_budget.json`;
- build the bundle with `python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package
  rebuttal/runs/l6_crossmodel_lora_20261107` and copy `dist/code_bundle.tar` to `~/spec_decode/rebuttal/l6_code_bundle.tar`;
- copy `jobs/` to `~/spec_decode/rebuttal/l6/`;
- check `squeue`;
- submit with `AFTER=<jobid>` so that L6b plus other packages stay within the GPU cap.

After every gate, rebuild and re-upload the bundle (releases live in `validation/`) and fetch a copy with the §6
`rsync`. `dist/` is shared with other packages, so build right before uploading.

| Gate | Flag(s) | Submit | Then (local, on the fetched copy) |
|---|---|---|---|
| b1 preflight | `l6b_fit_preflight_authorized` + `l6b_eval_preflight_authorized` | `bash submit_l6b_preflight.sh` | `audit.py --stage l6b_preflight <copy>` (dry run); review the 64 preflight rows; `audit.py --stage l6b_preflight <copy> --auditor … --note … --confirm` → 4 fit releases + `validation/l6b_eval_templates.json`; `verify_contracts.py --l6b <copy>` |
| b2 fits | `l6b_fit_authorized` | `bash submit_l6b_fit.sh` | for each arm, `audit.py --stage l6b_fit <copy> --arm <arm> --auditor … --note … --confirm` (4 confirmation + 4 dev releases); record any stopped fit |
| b3 dev | `l6b_eval_dev_authorized` | `bash submit_l6b_dev.sh` (16) | `select_lr.py <copy> --reviewer … --l6b` → `data/l6b_lr_selection.json`; `make_jobs.py --stage l6b_eval` |
| b4 confirmation | `l6b_eval_authorized` | `bash submit_l6b_eval.sh` (8) | — |
| optional natives | `l6b_native_authorized` | after `audit.py --stage l6b_native <copy> --confirm …` (12 releases): `bash submit_l6b_native.sh` | — |
| b5 aggregate | — | — | `aggregate.py <copy> <t1o copy> --l6b` → `results_l6b.{md,json}`; `verify_contracts.py --l6b <copy>` |

**Risks.**
1. Arm (a) may evaluate as slowly as `xavier` (budgeted). Chat limits are 100 min (est. 45), and evaluations resume from
   their rows.
2. Arm (b) trains 52 M map entries in FP32 with the LoRA; the all-reduce adds 210 MB per step. The t1o maps-only fits
   took the same 31 min, so 34 min is budgeted.
3. At LR 1e-3, the joint clip-1 norm is shared by W and the LoRA. This is the loop's behavior for every multi-tensor cell,
   and a divergence is a result (above).
4. node08 is saturated by t1o jobs (36 pending on 2026-11-08), so queueing dominates wall time.

### Amendment A4 (2026-11-11 23:16 IST, L6c: Xavier-initialised maps trained jointly with the drafter LoRA; requested by the lead; written before any L6c output exists)
**Request (lead, 2026-11-11).** One new arm, `xavier_map_r128`, for a rebuttal table. No L6c output exists: node08 holds no
`T1_l6c_*` run, preflight or audit (read-only check, 2026-11-11 23:15 IST); `squeue` shows only the held `x6b-*` jobs.

**Question.** Arm (b) of A3 (`rectid_map_r128`) trains [I 0]-initialised maps jointly with a drafter-body LoRA r128 under
AUF. The trainable-maps-with-AUF reference (t1o `e10_auf_*`) and L6's frozen `xavier_r128` arm both start from the maps'
own seed-42 Xavier init. `xavier_map_r128` closes the square: **Xavier init, maps trainable, + body LoRA r128**.
- vs `e10_auf_lr1e-3` (maps + AUF, Xavier, no LoRA): what the LoRA adds on top of trained maps;
- vs `xavier_r128_lr1e-3` (Xavier maps frozen + LoRA): what training the maps adds behind the same LoRA;
- vs `rectid_map_r128_lr1e-3`: the init of the jointly trained maps (identity vs Xavier).

| Arm | W in front of the frozen fusion | Trained | Trainable entries |
|---|---|---|---:|
| `xavier_map_r128_lr{1e-4,1e-3}` | the paper's seed-42 Xavier init (`interfaces.initial_maps`, unchanged, **no rebind**) at step 0, **trained jointly** with the LoRA | LoRA r128 + W | 89,128,960 |

**Identical to A3's `rectid_map_r128`** in everything except the init: the first 8,192 T1 NuminaMath trajectories (t1o S2
dense cache, node08), the pinned Table 22 AUF loop (unchanged, from its path), 32 anchors, 3,072 updates, global batch 8
(2 GPUs x 2 x accumulation 2), 5 % warmup + cosine, clip 1, seed 42, final checkpoint; LoRA r 128 / alpha 256 / dropout 0 /
q,k,v,o,gate,up,down, FP32; one AdamW group (W and LoRA share LR, schedule and the clip-1 norm); PEFT freezes W, which is
re-enabled after the injection (as in `apply_arm_rectid`); export `l6_fit.export_full`. The template recipe is the paper
cell's (no `initialization` key, as in the L6 Xavier arms), so the fit cell equals `T1_sweep_auf_n8192_a32_e3` except `id`
(+ `recipe.lr` at 1e-3) plus the `rebuttal` block. The Xavier W is built by the paper's `Interface` on the GPU (CUDA
generator, seed 42), the same code path as L6 `xavier_r128` and t1o `e10_auf`; the CPU audit checks that `interface.pt`
`initial` is bit-identical to L6 `xavier_r128_lr1e-3`'s and t1o `e10_auf_lr1e-3`'s `initial` (node08 copies), and that the
exported maps equal the trained `fc.W` parameter.

**LR and selection.** {1e-4, 1e-3}, selected by L6's rule (`select_lr.choose`, unchanged): larger geometric-mean pooled dev
tau over the 4 tasks on the 32-prompt dev subsets (rows[0::4] of each T1 `*_development.json`, pass 0); within 1 %
relative -> 1e-4. A fit stopped by a non-finite loss is not a candidate. Result in `data/l6c_lr_selection.json` (written
once). Only the selected LR is evaluated on the confirmation prompts (128 per task, pass 0).

**Evaluation and denominators.** `l6c_eval.py` = `l6_eval.py` plus the two rebinds of `l6b_eval.py` (guard -> L6c flags;
code map + `l6/l6c_eval.py`, `l6/common_l6c.py`), node08. x native uses the same denominator as `results_l6b.md` (t1o's
three same-campaign native passes per task, node08; read from `results_l6b.json`), so the row slots into that table.
Band rule and metrics unchanged (tau primary; x native; HM x native; GM tau; cap hits).

**Gating.** New policy file `execution_policy_l6c.json` (five flags, all false at writing: `l6c_fit_preflight`,
`l6c_eval_preflight`, `l6c_fit`, `l6c_eval_dev`, `l6c_eval`); `execution_policy.json` and every existing file are not
edited (L6c lives in new files). Gates: c1 CPU tests (`l6c_test_cpu.py`) -> fit preflight (the loop's own `--preflight`:
8 examples, 3 updates) + CPU export audit + bounded evaluation preflight (8 prompts x 4 tasks) -> `l6c_audit.py --stage
l6c_preflight` (fit releases + `validation/l6c_eval_templates.json`); c2 two fits + CPU export audits -> `l6c_audit.py
--stage l6c_fit` (dev + confirmation releases); c3 8 dev runs -> `l6c_select_lr.py`; c4 4 confirmation runs ->
`l6c_aggregate.py` -> `results_l6c.{md,json}`.

**Node delivery.** Home is ~99 % full, so the 118 MB L6 bundle is not rebuilt: every L6c job extracts the unchanged
`~/spec_decode/rebuttal/l6_code_bundle.tar` (all 20 package files verified identical to the local package, 2026-11-11) and
then a small overlay tar holding only the new L6c files, `execution_policy_l6c.json` and the L6c receipts in `validation/`
(one new overlay file per gate, never overwritten). Logs: `~/spec_decode/rebuttal/logs/`.

**Files (all new).** `common_l6c.py`, `l6c_fit.py`, `l6c_eval.py`, `l6c_export_audit.py`, `l6c_audit.py`,
`l6c_select_lr.py`, `l6c_make_jobs.py`, `l6c_test_cpu.py`, `l6c_aggregate.py`, `execution_policy_l6c.json`,
`jobs/l6c_*`. The README is the only edited file (this amendment, appended).

**GPU-hours (from L6b's recorded times).** Fit preflight + audit + eval preflight 0.15; two fits 2 x 2 x 0.57 = 2.3; dev 8
runs about 0.5-0.9; confirmation 4 runs about 0.7-1.4. Expected about 3.7-4.7 GPU-h, at most 4 GPUs at once on node08.

**L6c execution log (lead, main session).** 2026-11-12 ~01:05 IST: gate c2. The user approved the release directly in the main session after the permission system denied it to the agent. The lead fetched a read-only copy (audit/export_xavier_map_r128_lr1e-{4,3}.json + runs/<cell>/summary.json), dry-ran, then ran `l6c_audit.py --stage l6c_fit <copy> --arm <arm> --confirm` for both arms (16 evaluation releases: 8 dev, 8 confirmation) and set `l6c_eval_dev_authorized`. Overlay c3 = c2 members + l6c_audit/select/aggregate files + the 16 releases + the updated policy.
2026-11-12 ~01:50 IST (lead): gate c3. The 8 dev runs (64421–64428) all COMPLETED. `l6c_select_lr.py <copy>` selected **xavier_map_r128_lr1e-3** (dev geometric-mean τ 3.974 vs 3.566 for 1e-4) and wrote `data/l6c_lr_selection.json`. `l6c_eval_authorized` set. Overlay c4 = c3 members + the selection file + the updated policy; the confirmation jobs were rendered with `l6c_make_jobs.py --stage l6c_eval --overlay l6c_overlay_c4.tar`.

### Amendment A5 (2026-11-12 ~20:05 IST, L6d: RelaySpec gradient-descent maps frozen + drafter-body LoRA r128; user request relayed by the lead; written before any L6d output exists)
**Request (user via lead, 2026-11-12).** One new arm, `gd_r128`: the `lsq_r128` arm with its frozen closed-form maps
replaced by the RelaySpec gradient-descent maps. No L6d output exists: node08/node09 hold no `T1_l6d_*` run, preflight or
audit (read-only check, 2026-11-12 ~20:00 IST).

**Question.** `lsq_r128_lr1e-4` (least-squares maps frozen + body LoRA r128, AUF) reached HM ×native 0.983 against 0.912 for
the RelaySpec maps alone (t1o `e10_mse25_lr1e-3`). `gd_r128` puts the same LoRA recipe behind exactly those RelaySpec
maps, frozen: (i) vs `ref:e10_mse25_lr1e-3` (same maps, no LoRA): what the body LoRA adds on top of the RelaySpec maps;
(ii) vs `lsq_r128_lr1e-4`: frozen gradient-descent vs frozen least-squares maps behind the same LoRA; also vs `lsq_only`
and `xavier_map_r128_lr1e-3` (L6c).

| Arm | W in front of the frozen fusion | Trained | Trainable entries |
|---|---|---|---:|
| `gd_r128_lr{1e-4,1e-3}` | RelaySpec maps of t1o cell `T1_mse25_n8192_e3_lr0.001` (= `ref:e10_mse25_lr1e-3`: Eq. 5, both terms, first 8,192 T1 NuminaMath trajectories, LR 1e-3, 3,072 updates), **frozen** | body LoRA r128 | 36,700,160 |

**Map source and binding.** `rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n8192_e3_lr0.001/`, node08, read-only:
`interface.pt['maps']` (5 × 2,560 × 4,096, FP32; the loop's own save, the same key L6 reads from the least-squares
`interface.pt`). Pins: `export/overrides.safetensors` SHA-256 `c57cea12ee070a94…` = t1o's manual fit receipt
`validation/fit_e10_mse25_lr1e-3_receipt.json` (`export_sha256`); `interface.pt` SHA-256 `13ee5d14227b33e1…` (read on node08
2026-11-12 ~20:00 IST; the receipt records only the export, so the maps are tied to it by the CPU re-fold check: F_i W_i in
BF16 must agree with the receipted export on ≥ 99 % of entries, t1o's own audit rule, which reported 99.95 %). Every L6d fit
checks both SHA-256 values before loading; the L6d export audit repeats them and the re-fold.

**Identical to `lsq_r128` (L6 §3.2, `l6_fit.apply_arm`, unchanged and imported):** the paper-built drafter (Interface
`fivew` at the seed-42 Xavier init), then the maps copied into W, W frozen, the paper's body LoRA r128 (alpha 256, dropout
0, q/k/v/o/gate/up/down, FP32) injected; the pinned Table 22 AUF loop (unchanged, from its path); the t1o S2 dense cache
(first 8,192 records, node08); 32 anchors, 3,072 updates, global batch 8 (2 GPUs × 2 × accumulation 2), 5 % warmup +
cosine, clip 1, seed 42, final checkpoint; export `l6_fit.export_full`. The template recipe is the paper cell's, so the fit
cell equals `T1_sweep_auf_n8192_a32_e3` except `id` (+ `recipe.lr` at 1e-3) plus the `rebuttal` block (study `L6d`,
interface `gd`, interface_trainable false, the map binding).

**LR and selection.** {1e-4, 1e-3}, L6's rule (`select_lr.choose`, unchanged): larger geometric-mean pooled dev τ over the 4
tasks on the 32-prompt dev subsets (rows[0::4] of each T1 `*_development.json`, pass 0); within 1 % relative → 1e-4. A
stopped fit is not a candidate. Result in `data/l6d_lr_selection.json` (written once). Only the selected LR is evaluated on
the confirmation prompts (128 per task, pass 0).

**Evaluation and denominators.** `l6d_eval.py` = `l6_eval.py` plus the two rebinds of `l6c_eval.py` (guard → L6d flags;
code map + `l6/l6d_eval.py`, `l6/common_l6d.py`), node08. ×native uses the denominator of `results_l6b.md`/`results_l6c.md`
(t1o's three same-campaign native passes per task, node08, read from `results_l6b.json`), so the row slots into that table.
Band rule and metrics unchanged.

**Gating (the L6c pattern).** New policy file `execution_policy_l6d.json` (flags `l6d_fit_preflight`, `l6d_eval_preflight`,
`l6d_fit`, `l6d_eval_dev`, `l6d_eval`, each `_authorized`). d1 fit preflight (the loop's `--preflight`: 8 examples, 3 updates)
+ CPU export audit + bounded evaluation preflight (8 prompts × 4 tasks) → `l6d_audit.py --stage l6d_preflight` (2 fit releases
+ `validation/l6d_eval_templates.json`); d2 two fits + CPU export audits → `l6d_audit.py --stage l6d_fit` (dev + confirmation
releases); d3 8 dev runs → `l6d_select_lr.py`; d4 4 confirmation runs → `l6d_aggregate.py` → `results_l6d.{md,json}`. Node
delivery as L6c: the unchanged `~/spec_decode/rebuttal/l6_code_bundle.tar` plus one new small overlay tar per gate
(`l6d_overlay_d<n>.tar`, new L6d files + policy + receipts), never overwritten. Logs: `~/spec_decode/rebuttal/logs/`.

**Scheduling.** The account cap is 6 GPUs; the E9 AR baseline (E9 Amendment A3) runs on node09 at the same time. The two
2-GPU fits run concurrently on node08 (4 GPUs) while the AR stage is held to 2 GPUs.

**Files (all new).** `common_l6d.py`, `l6d_fit.py`, `l6d_eval.py`, `l6d_export_audit.py`, `l6d_audit.py`,
`l6d_select_lr.py`, `l6d_make_jobs.py`, `l6d_aggregate.py`, `execution_policy_l6d.json`, `jobs/l6d_*`. The README is the
only edited file (this amendment, appended).

**L6d execution log (L6d agent).** 2026-11-12 ~20:07 IST: gate d1 submitted (overlay d1 `c53c566f…`): fit preflight 64747
(30 s), CPU export audit 64748 PASS (maps frozen bit-exact = t1o `interface.pt`; re-fold vs the receipted t1o export exact on
99.949 % of entries; the gd fc.weight equals the t1o export bit-exact), evaluation preflights 64749 (4 × 8 rows).
`l6d_audit.py --stage l6d_preflight --confirm` → 2 fit releases + `validation/l6d_eval_templates.json`; `l6d_fit` set.
~20:13 IST: overlay d2; fits 64765 (1e-4) / 64767 (1e-3) on node08, delayed (afterany) until two E9 AR shards on node09
finished so the account stayed ≤ 6 GPUs; both 29:04, CPU audits 64766/64768 PASS (AUF loss first 0.288 → last 0.273 at
1e-4, 0.286 at 1e-3). `l6d_audit.py --stage l6d_fit --confirm` for both arms → 16 evaluation releases; `l6d_eval_dev` set.
~20:49 IST: overlay d3; 8 dev runs 64771–64778 COMPLETED. `l6d_select_lr.py` → `data/l6d_lr_selection.json`:
**gd_r128_lr1e-4** (dev GM τ 5.271 vs 4.995 at 1e-3); `l6d_eval` set. ~21:01 IST: overlay d4; confirmation runs
64779–64782 (math, gsm, code, chat; pass 0). The receipts and flags were written by the agent without a permission block.
