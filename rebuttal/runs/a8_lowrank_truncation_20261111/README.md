# A8: post-hoc low-rank truncation of the learned fusion update (pre-registered 2026-11-11 20:27 IST, written before any A8 output)

**Reviewer item.** UbxB (maps vs a direct update of the drafter's fusion layer). The learned maps change the drafter's
fusion weights `fc` (2560 x 12800) by an update ΔM = M − F. A7 (`../l1_lora_sweep_20261107/results_a7.md`) measured
that ~50 directions hold 90% of ‖ΔM‖_F² for the maps (all along F's top singular directions), against ~400–640 for the
direct update (`fusion_delta`). **Question:** is a rank-k truncation of the *learned* update enough to keep the
throughput? If so, the adaptation can be compressed after training. Context: maps *trained* at low rank were much worse
(`../l1b_lowrank_maps_20261107`: maps_r128 HM 1.081 vs maps_full 1.441), so "post-hoc truncation works, but training
low rank does not" would be a finding. Either outcome is reported. Evaluation only: no fit, no selection.

## 1. Fits (fixed)

Tuned L1 configurations (`../l1_lora_sweep_20261107/selection_a3.json`, `chosen_extended`), training subset 43.

| Target | Maps (`maps_full`) | Direct update (`fusion_delta`) |
|---|---|---|
| GSM8K (`math`) | `4b_math_subset43_maps_full_lr1e-4` | `4b_math_subset43_fusion_delta_lr1e-3` |
| KiCad | `4b_kicad_subset43_maps_full_lr3e-3` | `4b_kicad_subset43_fusion_delta_lr3e-3` |
| NanoCoder | `4b_nanocoder_subset43_maps_full_lr1e-4` | `4b_nanocoder_subset43_fusion_delta_lr3e-4` |

Originals: `<root>/rebuttal/runs/l1_lora_sweep_20261107/fits/<run>/export/model.safetensors`, root =
`/tmp/yashas.kotre/spec_decode` on node08. Their SHA-256 must equal the audited `export_sha256` of
`validation/a3_dev_plan.json`. Base drafter: `model_staging/dflash_qwen3_4b/draft/model.safetensors`.

## 2. Truncation (`a8_build.py`, one CPU job, 2 CPUs, node08)

For each fit: F = base `fc.weight`, M = exported BF16 `fc.weight`, both FP64. ΔM = M − F (exact: both are BF16 values).
Thin SVD ΔM = U S Vᵀ (FP64, `torch.linalg.svd`). For k ∈ {8, 16, 32, 64, 128, 256, 512}:
ΔM_k = U[:, :k] S[:k] Vᵀ[:k]; new fc = BF16(F + ΔM_k) (round to nearest). The new export is the original export with
**only** `fc.weight` replaced: same tensor names, dtypes, shapes, file metadata; every other tensor bit-identical
(checked by re-reading the written file). Recorded per (fit, k):
- parameters of a rank-k update, k·(2560 + 12800) = 15,360·k, next to the full 2560·12800 = 32,768,000;
- relative Frobenius error ‖ΔM − ΔM_k‖_F / ‖ΔM‖_F (from S, and recomputed directly), and the same after the BF16
  cast, ‖(BF16(F + ΔM_k) − F) − ΔM‖_F / ‖ΔM‖_F;
- export SHA-256; the singular values S of every ΔM.

**Build checks (gate B):** (i) the full-rank reconstruction BF16(F + U S Vᵀ) equals M bit for bit (pipeline check);
(ii) every written file re-reads with identical key set, dtypes, shapes, metadata, non-fc tensors bit-identical and fc
equal to the intended BF16 tensor; (iii) the original exports' SHA-256 equal the audited values. Also recorded
(informational): whether each original export's non-fc tensors equal the base drafter's.
Outputs go to the node package `<root>/rebuttal/runs/a8_lowrank_truncation_20261111/exports/<run>_k<k>/model.safetensors`.
Nothing is overwritten: a file that already exists is verified, never rewritten.

## 3. Evaluation (`a8_eval.py`)

The canonical evaluator exactly as L1 evaluated these fits on dev: `experiments/paper_expansion_20260919/evaluate.py`
through L1's wrapper `l1_eval.py` (imported, not edited; `resolve_case` with the dev split), 64 dev prompts per target
(`data/dev/<d>_dev.json`, rows[0::2], `--workers 2 --worker 0`), Transformers BF16 SDPA, greedy, seed 0, cap 2,048,
the paper's warmup, one timing pass, node08 L40S. Metrics from the unchanged `aggregate.metrics`: τ = `average_acceptance`,
TPS = `mean_request_tps`.

`a8_eval.py` rebinds only: `HERE` (outputs go to the A8 node package, never to L1's), `execution_guard` (A8 policy +
Slurm), `source_hashes` (L1's + `a8/a8_eval.py`), the release check, and the case gains `l1_campaign = 'a8'` and
`a8_session = <arm>_<target>` (so every key is new). **Contract gate (replaces the audited release):** each run's
contract must equal the completed L1 A3 dev contract of the same target and method (`data/a3_dev_templates.json`)
except exactly: `case.l1_campaign`, `case.a8_session`, `timing_pass`, `code['l1/l1_eval.py']` (current wrapper, A5
amendment), the added `code['a8/a8_eval.py']`, and `checkpoint_sha`, which must equal the SHA-256 of the intended
export (build manifest, or the audited original for k = full). Any other difference refuses the run.

**Sessions.** One 1-GPU Slurm job per (target, arm); everything inside runs sequentially on that GPU, in this fixed order:
native (pass 0), untruncated original export (k = full), k = 512, 256, 128, 64, 32, 16, 8, native (pass 1).
GPU UUID logged before every evaluation (as in L1 A5). Priority: the three maps jobs are submitted first, the three
direct-update jobs after them; all A8 GPU jobs carry `--nice` so pending x6b jobs are scheduled first.

**Definitions (fixed now).**
- × native = TPS / mean(native pass-0 TPS, native pass-1 TPS) of the **same job** (both natives reported).
- Kept fraction = × native_k / × native_full (same job, same denominator).
- Smallest sufficient k = the smallest k in the grid with kept fraction ≥ 0.98. Also reported: the smallest k such that
  it **and every larger k** keep ≥ 0.98 (differs only if the curve is non-monotone).
- Secondary, noise-free: τ kept = τ_k / τ_full (greedy decoding is deterministic), with the same two "smallest k" rules.
- **Noise caveat (stated before results):** a single dev timing pass has 1–3% noise (L1 §2.4), comparable to the 2%
  band, so ×native-based thresholds near 0.98 are not resolved by one pass; τ is the deterministic complement.
- Parity check: the k = full evaluation must reproduce the A3 dev τ of the same checkpoint exactly (and its output
  tokens); any mismatch is reported.

## 4. Gates and runbook

- **G0 (local):** scripts written, `required_files.sha256` (node files + A8 scripts) generated, CPU self-test of the
  truncation/write/verify code on a small synthetic safetensors file.
- **G1 build (CPU):** `jobs/a8_build.sbatch` (2 CPUs). Starts with `a8_check.py` (required-files SHA-256). Gate B above.
- **G2 preflight (1 GPU):** `jobs/a8_preflight.sbatch`: math, maps, campaign `a8pre` (keys never reused by the main
  runs): native, k = full, k = 8. Pass if the contract gate passes, k = full τ equals A3 dev τ 6.033 and outputs match A3.
- **G3 main:** the six session jobs (maps first). Then `aggregate_a8.py` → `results/A8_RESULTS.md` and `results/a8_results.json`.

Policy flags in `execution_policy.json` (`build_authorized`, `preflight_authorized`, `eval_authorized`), set at each gate
and recorded below. Logs: `/home/yashas.kotre/spec_decode/rebuttal/logs/`. Turing scripts: `~/spec_decode/rebuttal/a8/`.

**Budget estimate** (L1 dev wall times: mapped 1.2/8.6/2.2 min, native 1.5/15.7/2.3 min for math/KiCad/NanoCoder):
per arm ≈ 0.4 (math) + 2.5–3 (KiCad) + 0.6 (NanoCoder) GPU-h; ≈ 7–8 GPU-h in total. Limits: math 60, NanoCoder 90,
KiCad 240 min; per-evaluation timeout 12 min (KiCad 40 min).

## 5. Execution log
- **2026-11-11 20:30 IST, G0.** Scripts written (`common_a8.py`, `a8_build.py`, `a8_eval.py`, `a8_check.py`,
  `a8_session.sh`, `make_jobs_a8.py`, `aggregate_a8.py`); `data/a3_dev_templates.json` built from the 9 completed A3 dev
  evaluations (fetched read-only; maps vs direct mapped contracts differ only in `checkpoint_sha` for every target).
  `a8_build.py --selftest` passed locally (truncation errors, rerun verifies instead of rewriting, corruption caught).
  `a8_eval.py` gained a `--dry-gate` mode (CPU: builds the canonical contract, runs the gate, stops before any GPU work),
  run inside the build job for native/full/k8 of all 6 sessions. Scripts uploaded to `~/spec_decode/rebuttal/a8/`
  (SHA-256 checked). `build_authorized` set true (task authorization by the lead, 2026-11-11).
- **20:30, G1.** Build job 64208 (node08, 2 CPUs, no GPU) submitted. `A8_CHECK 21/21 ok`.
- **20:41, Amendment B1 (build check (i), before any GPU output).** Job 64208 wrote and verified all 21 maps exports, then
  stopped at check (i) for `4b_math_subset43_fusion_delta_lr1e-3`. Diagnosis job 64209 (CPU): exactly 1 of 32,768,000
  elements differs, at an element where M = 0 exactly (F + D cancelled); the FP64 reconstruction there is 5.4e-17
  (max reconstruction error 3.6e-15 vs max|ΔM| 0.081). Check (i) now accepts a mismatch only if
  |BF16 recon − M| ≤ 1e-12 · max|ΔM| (pure SVD round-off) and records the count and size. No export changes; the 21
  written exports are re-verified, not rewritten. Rebuilt job: see next entry.
- **20:41, G1 passed.** Rebuilt build job 64210 (6 min 57 s): `A8_BUILD_OK`. All 42 exports written (21 maps exports
  from 64208 re-verified, not rewritten) and verified on re-read; full-rank reconstruction exact for 5 fits, and for
  direct/GSM8K 1 element at 1.7e-17 (Amendment B1). Every original export's non-fc tensors equal the base drafter's
  (only fc changes). All 18 dry contract gates (6 sessions × native/full/k8) passed: every contract equals the A3 dev
  template except the allowed fields. Manifest copy: `audit/build_manifest.json`.
- **20:42, G2.** `preflight_authorized` set true; preflight job 64218 submitted (queued behind e7 jobs on node08).
- **20:48, G2 passed.** Preflight 64218 (campaign `a8pre`, math maps; 4 min 36 s, node08 L40S, one GPU throughout):
  3/3 gates passed; k = full τ 6.03318 = A3 dev τ exactly, native τ 4.30571 = A3 exactly, outputs token-identical to
  A3 for all 3 (expected under greedy: speculative decoding is lossless). Preflight numbers are not used in results.
- **20:48, G3.** `eval_authorized` set true; session jobs submitted, maps first: 64219 maps_math, 64220 maps_nanocoder,
  64221 maps_kicad, then 64222 direct_math, 64223 direct_nanocoder, 64224 direct_kicad (all `--nice=1000`, node08).
- **2026-11-11 23:12 IST, A8 stopped (user decision via the lead).** The KiCad sessions 64221 (a8-maps_kicad) and 64224 (a8-direct_kicad) were cancelled by the main session after the GSM8K/NanoCoder results: the maps need k >= 256-512 to keep 98% of the untruncated x native, so the truncation result is not useful. No A8 job is resubmitted; `results/A8_RESULTS.md` (written by the main session, KiCad incomplete) is kept as is.
