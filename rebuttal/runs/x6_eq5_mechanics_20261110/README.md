# X6: optimization mechanics of Eq. 5 (pre-registered 2026-11-10, written before any X6 output)

**Reviewer item.** 1TGT Weakness 2: "Since the drafter receives only the fused features, what additional benefit does
matching each feature stream provide beyond matching the fused context? Is this mainly intended for stable training or to
improve transfer performance?"

**Theory and predictions.** `rebuttal/notes/eq5_optimization_theory.md` (copied below). Reference runs: the three E6 arms
of `rebuttal/runs/t1_objectives_20261107` (T1o), seed 42, Qwen3-8B target <- Qwen3-4B DFlash drafter, canonical recipe
(16,384 NuminaMath trajectories, 25% prompt+response positions, 6,144 updates, AdamW LR 1e-3, 5% warmup + cosine, clip 1,
global batch 8 on 2 GPUs), only the Eq. 5 mode differing: `e6_both` (paper Eq. 5), `e6_perstream`, `e6_fused`.
T1o is reused by import only (`common_t1o`, `t1o_losses.install_eq5`, `install_gradnorm`, data/fit locations); no T1o
file is edited. All jobs run on Turing node08 (the S2 half cache and T1o fits are there), <= 2 GPUs per job.

Notation: streams h_i (new target, layer i), originals y_i, maps W_i, frozen fusion blocks F_i, N = RMSNorm,
D(a,b) = ||a-b||^2/||b||^2. P(W) = (1/5) sum_i D(W_i h_i, y_i) (per-stream term), C(W) = D(N(sum_i F_i W_i h_i), N(sum_i F_i y_i))
(fused-context term). Eq. 5 trains P + C.

## Predictions (from the notes, fixed now)

* **2b (non-identifiability of C).** By Cauchy interlacing lambda_min(Sigma_X) <= min_i lambda_min(Sigma_{h_i}); adjacent residual-stream
  layers are highly correlated, so Sigma_X has many near-zero eigenvalues: perturbations with sum_i F_i Delta_i h_i ~ 0 barely change C
  while moving each stream far from y_i. Fused-only training reaches a low fused error but drifts along these directions.
* **2c (bounded vs unbounded gradients).** The RMSNorm Jacobian scales like 1/||z|| and removes the radial part, so C's gradient is
  bounded; P's gradient (W_i h_i - y_i) h_i^T / ||y_i||^2 grows with the feature norm and blows up at small-target-norm positions.
  Per-stream-only training has heavy-tailed gradients and loss spikes; fused-only is smooth.
* **2d (together).** Hessian(P + C) >= Hessian(P): Eq. 5 inherits identifiability from P; the bounded fused gradient damps P's spikes.
  Eq. 5 is both drift-free and nearly spike-free.

## Experiments and pre-registered decision rules

### S1 conditioning (no training) — `s1_spectra.py`, 1 GPU
Fitting features of the canonical fit: the paper's quarter view (mse25 `cache_view`, T1o S2 half cache), examples taken in a
fixed random order (`random.Random(20261110)`) until >= 250,000 positions; example-equal weights 1/(n_pos x n_examples) (the
loss's weighting). FP64 accumulation and `eigvalsh` on the GPU (no randomized methods). Matrices: joint uncentered second moment
Sigma_X (20480^2; the data factor of the Hessian of a bias-free linear map), its 5 diagonal blocks Sigma_{h_i} (4096^2), centered
versions, the exact data factor of P's Hessian per stream (weights 1/(5(||y_i||^2+1e-6))), and the Gauss-Newton data factor of C at
the target (weights d/(||Fy||^2 ||N(Fy)||^2), RMSNorm projection ignored). Reported: lambda_max, lambda_min, condition number, entropy
effective rank, counts below 1e-4/1e-6/1e-8 x lambda_max, the interlacing check, the number of joint eigenvalues below
min_i lambda_min(Sigma_{h_i}), adjacent-stream canonical correlations (ridge 1e-6 x mean eigenvalue) and R^2 of h_{i+1} from h_i.
Input-side spectra (optional in the plan) are not computed.
**Held if** (i) lambda_min(Sigma_X) < 1e-2 x min_i lambda_min(Sigma_{h_i}) and (ii) the joint count below 1e-6 x lambda_max(Sigma_X) exceeds the
sum over streams of the per-stream counts below 1e-6 x their own lambda_max and (iii) every adjacent pair has a top canonical
correlation >= 0.99.

### S2 seeds / identifiability / stability — `fit_x6.py`, 6 fits x 2 GPUs
`e6_both`, `e6_fused`, `e6_perstream` refit with seeds **43 and 44** through the paper loop `dflash_mse25_20260914/train.py`
(T1o's E6 rebinding, reproduced in `fit_x6.py`). **What the seed controls (and nothing else changes):** (1) the Xavier-uniform
init of the five maps (`interfaces.initial_maps(ds, dt, seed)`, own CUDA generator) and (2) the epoch data order
(`random.Random(seed + epoch)`). The loop's `torch.manual_seed(42)` and per-micro-batch seeds feed no random operation on the
reconstruction path and stay unchanged. The trainer hard-codes 42, so the wrapper rebinds `interfaces.initial_maps` and the
trainer's `random` name; for seed 42 both are the identity (`tests/test_cpu.py`: maps, order, first-update loss and gradient
bit-identical for all three modes). Same instrumentation as T1o (both Eq. 5 terms per micro-step on rank 0, pre-clip
gradient norm per update) plus the per-rank batch indices (order audit).
Metrics for all 9 runs (seed 42 = T1o logs): spikes (rank-0 update loss = mean of its 2 micro-step losses of the optimized term
> 2 x median of the previous 100 updates, update index >= 400), largest jump, grad-norm median / CV (second half) / p99,
clipped fraction (pre-clip norm > 1), per-stream and fused term at 10% / 50% / end (mean of the 64 updates ending there),
final per-stream and fused errors on the 25% positions of 256 fitting trajectories (S3 `insample`); mean and min–max over seeds.
Identifiability (per arm, 3 seed pairs): ||W^a_i - W^b_i||_F/||W^a_i||_F per stream, the same for F_i W_i, and pooled relative
distances of the stream outputs W_i h_i and of the fused output before and after RMSNorm on held-out positions.
**Held if** (a) fused-only per-stream map distance >= 3x Eq. 5's (median over streams and pairs); (b) fused-only post-norm fused-output
distance <= 2x Eq. 5's while its stream-output distance >= 3x Eq. 5's; (c) per-stream-only map distance <= 1.5x Eq. 5's;
(d) stability: per-stream-only >= 10 spikes for every seed, Eq. 5 and fused-only <= 3 for every seed; (e) drift: fused-only
per-stream error at the end > at 10% for every seed, Eq. 5's end < 10% for every seed.
Dev evaluation of the new fits (optional in the plan) is **not run** unless all other parts finish with time to spare.

### S3 off-distribution cancellation — `s3_capture.py`, `s3_errors.py`, 1 GPU, forward passes only
Both Eq. 5 terms (expressions of `interfaces.Reconstruction.forward`, paper Reconstruction module) for the 9 fits on:
`insample` (25% positions of 256 fitting trajectories), `heldout_pos` (the other half-cache positions of the same trajectories),
and new paired T1 features captured with the paper's T1 feature definition (phase2 `capture.py`: AutoModel BF16 SDPA,
`hidden_states[l+1]`, layers 1/9/17/25/33) at the paper's 25% positions on the **Qwen3-8B greedy outputs of the four T1
confirmation cohorts** (MATH, GSM8K, LiveCodeBench code, UltraFeedback chat; 128 each, from T1o's native pass 0,
`data/s3_sequences.json`). Pairing-contract check: the same capture on 8 fitting trajectories must reproduce the training
features (relative error <= 2e-2 per side, audited).
**Held if** for both code and chat, averaged over seeds, fused-only's ratio (fused error OOD / fused error on `heldout_pos`)
exceeds Eq. 5's ratio.

### S4 source of per-stream spikes — `fit_x6.py --arm s4_perstream_s42`, `s4_attribution.py`
One instrumented rerun of `e6_perstream` at seed 42 through the same wrapper, stopped after the **first 2,048 updates**
(31 of the 52 reference spikes fall there); per supervised position and stream (both ranks, detached): ||y_i||^2,
||W_i h_i - y_i||^2, ||h_i||^2, fused error. Reproduction of the reference run is reported (loss of the same updates). For spike vs
non-spike updates: share of the update loss in the top-1 / top-10 positions, the ||y_i|| / ||h_i|| percentiles (population =
all logged position-streams) of the top-10 (position, stream) contributors, token types (prompt/response; position 0, special,
newline, whitespace, digit, word, punctuation), and counterfactual spike counts after removing the bottom-1% ||y_i||
position-streams (or the top-1% ||h_i||, or the top-0.1% relative errors) from every update's loss.
**Held if** in spike updates (median) the top-10 (position, stream) pairs carry a larger share of the loss than in non-spike
updates and > 50% of them have ||y_i|| below the population 10th percentile, and removing the bottom-1% ||y_i|| position-streams
removes at least half of the spikes.

## Gates
`execution_policy.json` flags: `preflight_authorized` → `audit_x6.py --stage preflight` (fit preflights: 3 updates on 8
examples per seed arm, cell/instrumentation/init/order checks; S4 early stop; S1/S3 preflights incl. the pairing contract;
S4 analysis recomputes the logged loss) → `release_x6.py --stage preflight` (fit + S1/S3-capture receipts) → `fit_authorized`,
`s4_authorized`, `s1_authorized`, `s3_capture_authorized` → `audit_x6.py --stage fits` → `release_x6.py --stage s3_eval|s4_analysis`
→ `s3_eval_authorized`, `s4_analysis_authorized`. Bundle: `node_stage_20261106/build_code_bundle.py --package <X6> --package <T1o>`,
uploaded to `~/spec_decode/rebuttal/x6/code_bundle.tar` with a sha256 check; jobs extract it under the shared flock.

## Deviations from the lead's plan (decided before any output)
* **D1.** The matched-domain CodeAlpaca / UltraFeedback T1 collections (`dflash_matched_domain_20260922/collection/...`,
  rollouts and features) no longer exist on node08 scratch (checked 2026-11-10: directory absent; only 4-row preflight rollouts
  survive locally). S3 therefore captures new paired features on the Qwen3-8B outputs of the T1 confirmation prompts (code =
  LiveCodeBench instead of CodeAlpaca; chat = UltraFeedback as planned; MATH and GSM8K added), with the paper's T1 feature
  definition and a pairing-contract check against the training features.
* **D2.** S4 uses the first 2,048 updates (the plan allowed "~1,500").
* **D3.** In-domain held-out = held-out positions of the fitting trajectories (`heldout_pos`); every fitting trajectory is
  in-sample for the 16,384-example E6 fits. MATH/GSM8K outputs are a second, math-domain held-out set.

## Amendments

### A1 (2026-11-10 ~21:20 IST, user via the lead, before ANY X6 output existed; nothing had been submitted)
User reprioritization: "per-stream-only is already settled (it is spiky). Focus everything on finding the advantages of Eq. 5
(both terms) over fused-context-only." The design above is changed as follows; where A1 conflicts with the sections above,
A1 wins. No job had run (the first bundle upload had stalled and was abandoned; nothing was submitted).

* **S2** — 2 extra seeds (43, 44) for `e6_both` and `e6_fused` only (4 fits, not 6). Identifiability and stability stats for
  both vs fused (seed 42 per-stream-only is still reported from T1o's logs where it costs nothing). Rules (a), (b), (d), (e)
  apply to both vs fused; rule (c) and the per-stream part of (d) are dropped.
  **New, required: dev tau across seeds.** All 6 checkpoints (both/fused x seeds 42/43/44) on T1o's dev split (rows[0::4] of
  each T1 `<task>_development.json`, 32 prompts per task: MATH, GSM8K, LiveCodeBench, UltraFeedback chat), the canonical
  evaluator unchanged (`x6_eval.py`, same settings as T1o's E5 dev runs: greedy, cap 2,048, pass 0). Metric: pooled tau
  (emitted tokens per verification step incl. bonus, as T1o), per task and geometric mean over tasks; mean, SD and min–max over
  the 3 seeds. **Prediction (held if):** Eq. 5's spread (max–min over seeds of the geometric-mean tau) is smaller than
  fused-only's; also reported: per-task spreads and means. Gate: 8-prompt bounded preflight of the T1o `e6_both` export on the
  dev files → `audit_eval_x6.py` → per-checkpoint canonical releases (key = preflight contract with `checkpoint_sha`
  replaced by each released export's sha256).
* **S4** — dropped (code kept, not run).
* **S3** — kept for both vs fused (seeds 42/43/44) plus per-stream-only seed 42; rule unchanged (fused-only vs Eq. 5).
* **S1** — unchanged.
* **S5 (new) data efficiency.** `e6_both` and `e6_fused` at **2,048 and 4,096 trajectories** = the first n rows of the same
  16,384-trajectory cohort (the paper's T1 data-size cells `T1_mse25_n{4096,8192,16384}_e3_lr0.001` use the first n rows and
  3 epochs), same recipe otherwise: **3 epochs = 3n/8 updates (768 and 1,536)**, LR 1e-3, 5% warmup + cosine, clip 1, global
  batch 8, seed 42; cells = copies of the paper cell `T1_mse25_n4096_e3_lr0.001` with only id and (for 2,048) `examples`
  changed (`both_n4096` is therefore a rerun of the paper's 4,096 cell under a new id). The 16,384 point = the seed-42 T1o runs
  (with the S2 seed spread as the noise scale). Metrics: dev tau (as above) and the two Eq. 5 terms on held-out trajectories
  (`traj_ge4096`: 256 trajectories from rows 4,096–16,383, never seen by an S5 fit), on held-out positions and on the S3 OOD sets.
  **Hypothesis:** the per-stream term adds five supervised targets per position and makes the problem identifiable, so Eq. 5
  degrades less than fused-only when data is scarce. **Held if** at both 2,048 and 4,096 the relative drop of geometric-mean dev
  tau from 16,384 (seed 42) is smaller for Eq. 5 than for fused-only, **and** Eq. 5's fused-context error on `traj_ge4096` at
  2,048 is below fused-only's. Single seed per S5 cell: differences smaller than the 16,384-trajectory seed spread of S2 are
  reported as not resolved.
* GPUs: everything on node08 (data and T1o fits live there), at most 4 GPUs; well within the 6-GPU cap.

### A2 (2026-11-10, operational; no design change)
* Dev evaluations of the seed-42 checkpoints run on node09 (2 GPUs; total X6 GPUs = 4 on node08 + 2 on node09 = the 6-GPU cap),
  using the T1o exports that T1o had already relayed to the identical node09 path (sha256 = T1o fit receipts, re-checked by the
  evaluator's contract key). X6 exports are copied to node09 by the evaluation job itself (`make_relay_jobs.py`: `ssh node08 cat`
  into the identical node09 path, sha256 checked against the fit audit before use); node08 scratch is read-only/unmounted elsewhere.
* The first bundle upload stalled (home quota nearly full, 0.8 GB free); uploads now use `rsync -z --inplace` with a sha256 check.

### Execution log (lead, 2026-11-11)
The X6 subagent stopped on 2026-11-10 night (API usage limit) after all fits, S1 and S3 capture had run. The lead finished:
fits audit 63801 (PASSED) → `audit_eval_x6.py --release` (dev keys for the 8 X6 fits) → `release_x6.py --stage s3_eval`
→ `s3_eval_authorized` → bundle rebuilt/uploaded (sha256 checked) → dev evals 63802–63809 (node08) + S3 errors 63810 →
`aggregate_x6.py` on a fresh node copy (node08 + node09 evaluations). The earlier `results/X6_RESULTS.md` S1 table came
from the 16-trajectory preflight; the final one uses the full S1 run (772 trajectories, 250,330 positions).
