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

### A3 / X6B (2026-11-11 18:29 IST, lead request; pre-registered BEFORE any X6B measurement)
Extension "X6B" for 1TGT W2 (what does each Eq. 5 term contribute?). New files only (`*_x6b*`, `results/X6B_RESULTS.md`);
nothing above is changed. Own policy file `execution_policy_x6b.json`, own release receipts `validation_x6b/`, own node
output folders (`runs/<new cell ids with _x6b>`, `x6b/`).

**Disclosure.** The final Frobenius norms ‖W_i‖ and ‖F_i W_i‖ of the 9 S2/S5 fits are already in `results/X6_RESULTS.json`
(S3 output, fields `map_fro`/`merged_fro`) and were seen while preparing X6B (fused-only maps ≈ 4× larger than Eq. 5's). The
scale ratio, the scale/direction split, the LS reference and every training-dynamics quantity below had not been measured.

**Task A (does the per-stream term regularize the map scale?).** `x6b_scale.py` (forward passes, 1 GPU, node08) on every
existing fit (both / fused s42–44, per-stream s42, both / fused n2048 / n4096) on `heldout_pos` and the S3 MATH/GSM8K/Code/Chat
features: ‖W_i‖_F and ‖F_i W_i‖_F, both relative to (i) Eq. 5 seed 42 and (ii) a closed-form reference = per-stream weighted
least squares on the `insample` positions (weights of the per-stream term, 1/(n_pos·‖y_i‖²), FP64, ridge 1e-6·tr(A)/d), and to the
seed-42 Xavier init; per position z = Σ_i F_i W_i h_i (pre-RMSNorm) and f = F y: scale ratio r = ‖z‖/‖f‖ (mean, median, p1, p99),
cos(z, f), and the exact split of the pre-norm relative error ‖z−f‖²/‖f‖² = (r−1)² [scale part] + 2r(1−cos) [direction part]
(pooled means); the same per stream for W_i h_i vs y_i. Dynamics: the same quantities at map checkpoints of the Task B fits.

**Prediction (pre-registered):** "with the per-stream term, map norms and the scale ratio stay near the reference; without it
(fused only) they grow during training." Decision rules, all on `heldout_pos`:
* **A-final (existing fits, 16,384 trajectories):** HELD if for Eq. 5 (every seed) and per-stream-only, the median over streams of
  ‖W_i‖/‖W_i^LS‖ is in [0.67, 1.5] and the median scale ratio is in [0.9, 1.1]; AND for fused-only (every seed) the median
  over streams of ‖W_i‖/‖W_i^LS‖ > 1.5 and the median scale ratio is outside [0.67, 1.5].
* **A-dyn (LR 1e-3 hooked runs, checkpoints 0, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144):** HELD if fused-only's
  Σ_i ‖W_i‖_F and |log median r| are both larger at 6,144 than at 1,024 and at 1,024 than at 256; AND for Eq. 5 and per-stream-only
  Σ_i ‖W_i‖_F at 6,144 is within ×1.25 of its value at 512 and the median r is in [0.9, 1.1] at every checkpoint ≥ 512.
* **A-split (descriptive expectation from S6):** for fused-only the scale part is > 50% of the pre-norm fused error; for Eq. 5 the
  direction part is > 50%.

**Task B (LR sweep).** `both`, `fused`, `perstream` at LR 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, seed 42, canonical recipe otherwise
(16,384 trajectories, 25% positions, 6,144 updates, 5% warmup + cosine, clip 1, global batch 8, 2 GPUs), through `fit_x6.py`'s
setup unchanged (new arms registered in-process by `fit_x6b.py`; the only change to the injected cell is `recipe.lr`) plus one
optimizer step post-hook (X7 pattern) that saves the FP32 maps on rank 0 at the checkpoints above (reads parameters only, no RNG).
Non-interference: the hooked 1e-3 preflights must reproduce T1o's E6 preflights (loss history and export sha256); the full hooked
1e-3 runs are compared with the E6 runs (final loss, history max |Δ|, export sha256). Instrumentation as X6 (both terms, grad norms,
spikes = rank-0 update loss > 2× median of the previous 100 after update 400, clipped fraction). Final per-stream / fused errors on
`heldout_pos` (and Code/Chat). Dev evaluation: the canonical evaluator through `x6b_eval.py` (same mechanism as `x6_eval.py`) on
**rows[0::8] of each T1 `<task>_development.json` (16 prompts per task = every other prompt of X6's rows[0::4] cohort; the
evaluator's own `--worker 0 --workers 8` sharding; cohort marker `development_rows_0_mod_8_x6b_lr_sweep`)**, greedy, cap 2,048,
pass 0, every one of the 15 final exports + the native Qwen3-8B DFlash drafter on the same prompts and the same GPU type.
τ per task and geo-mean; × native = (mapped tokens/s) / (native tokens/s) per task (pooled tokens / pooled seconds) and harmonic
mean over tasks. Best LR per arm = highest geo-mean τ (descriptive; single seed, 16 prompts per task). Fits on node08 only
(the half cache is there); at most 6 GPUs for the account at any time; e7-* and other users' jobs are never touched.
If a fit diverges (non-finite loss: the loop asserts), it is reported as diverged, not rerun with changes.

#### X6B execution log
* 18:2x IST: Task A final-fit measurement `x6b_scale.py final` (job 64064, node08, 1 GPU, run from `~/spec_decode/rebuttal/x6b/`
  with a sha256 check, S6 pattern) → `x6b/x6b_scale_final_64064.json`.
* 18:34: `execution_policy_x6b.json` created with `preflight_authorized`, `eval_preflight_authorized`, `analysis_authorized` true;
  `fit_authorized`, `dev_eval_authorized` false. Bundle `x6b_dist/code_bundle.tar` (sha256 `40cfbf2d…`, import check OK) uploaded to
  `~/spec_decode/rebuttal/x6b/code_bundle.tar`, remote sha256 matched. Submitted 64067 `p1_fit_preflight` (node08, 2 GPUs: both/fused/
  per-stream at 1e-3 + both at 1e-2) and 64068 `p2_eval_preflight` (node09, 1 GPU: e6_both export + native, 4 tasks, bounded).
* Deviation (operational): dev evaluations (all 15 mapped + native) run on node09, exports relayed from node08 with sha256 checks (A2
  pattern), so every timing in × native comes from one node/GPU type; fits stay on node08.
* 18:35: first fit preflight 64067 failed before training (`torch.optim.optimizer` attribute import; no output written); fixed the
  import in `fit_x6b.py`, bundle rebuilt (sha256 `61a46d6f…`), resubmitted as 64070.
* 18:50: fit preflight 64070 audited: the hooked LR 1e-3 preflights of both / fused / per-stream reproduce T1o's E6 preflights
  **bit-for-bit** (loss history and export sha256 `1d74e905…`, `e90c82d9…`, `96d4a768…` identical); `both_lr1e-2` logs
  lr = 3.2552e-05 at update 1 (= 1e-2 / 307.2, warmup), so the LR injection is correct; checkpoints 0–3 saved. 15 fit receipts written
  (`validation_x6b/fit_<arm>_release.json`), `fit_authorized` set true. Bundle `ad841dbd…` uploaded (sha256 checked). Fits submitted in
  two dependency lanes (≤ 4 GPUs on node08 at any time), LR 1e-3 first: 64071–64078 (lane A) and 64079–64085 (lane B).
* 19:00: eval preflight 64068 (node09, NVIDIA L40S, 7 min) audited by `audit_eval_x6b.py` (PASS, 0 problems): e6_both export and native
  drafter, 4 tasks each, contracts = the X6B dev case. Native dev keys released (`x6b_eval/validation/`), `dev_eval_authorized` set
  true; mapped keys are released per fit once its export sha256 is read. Bundle `44a06a83…` uploaded (sha256 checked).
  Native dev evaluation 64087 (node09, 1 GPU) submitted.

### A4 (2026-11-11 19:05 IST, user reprioritization via the lead, after the Task A final-fit results and while the two hooked LR 1e-3 full fits were running; no sweep output existed)
"The full-length sweep is too slow; only a quick screen of whether an LR sweep is worth it." Changes (A4 wins over A3 where they conflict):
* The two running hooked full fits `both_lr1e-3` (64071) and `fused_lr1e-3` (64079) are kept (Task A within-run dynamics, A-dyn rule
  unchanged except that per-stream-only has no hooked run: the A-dyn rule is evaluated on Eq. 5 and fused-only only). The 13 queued
  full-length sweep fits (64072–64078, 64080–64085) were cancelled (scancel, own jobs only) before starting; the redundant 64-prompt
  native run 64087 had already completed (its records are kept, unused).
* **Screen fits:** 4,096 trajectories (first 4,096 rows; X6 S5 cell `T1_mse25_n4096_e3_lr0.001` with only id and LR changed),
  3 epochs = 1,536 updates, seed 42, LR ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} × {both, fused, per-stream}, no checkpoint hook.
  both/fused at LR 1e-3 = X6's `both_n4096` / `fused_n4096` (reused). 13 new fits (`common_x6b.SCREEN`, cells `T1_mse25_n4096_e3_lr*_x6b`),
  two dependency lanes on node08 (4 GPUs). Fit receipts from the 64070 preflight audit (same wrapper path, only the cell differs).
* **Screen evaluation: GSM8K only**, X6's 32 dev prompts (rows[0::4] of `gsm_development.json`, X6's cohort marker), canonical evaluator
  through `x6s_eval.py` (x6b_eval.py's mechanism with X6's cohort and `--workers 4`), greedy, cap 2,048, timing pass 0, all on node09
  (including the two reused X6 exports, relayed), with the native Qwen3-8B DFlash drafter on the same 32 prompts on node09.
  Reported: τ, × native (tokens/s mapped ÷ tokens/s native, pooled), final per-stream / fused errors (held-out positions), spikes;
  each arm's best LR (highest GSM8K τ) and its gain over LR 1e-3. Single seed, one task: a screen, not a selection.
* **Additional user request (× native for X6's 3-seed dev records):** native drafter on all 4 tasks × X6's 32 dev prompts on node09
  (64120) and node08 (64123, after the screen lanes), so every X6 record (seed 42 on node09, seeds 43/44 on node08) is compared with a
  native run on its own node; × native per task + HM, mean ± SD over seeds, Welch t-test both vs fused.
* Evaluation keys of `x6s_eval.py` are derived from the audited 64068 preflight contracts by substituting only the cohort marker, the
  wrapper code hashes and the checkpoint (`audit_eval_x6s.py`, logged in `audit/x6s_keys.jsonl`); any other difference on the node makes
  the evaluator refuse to run (safe failure).
* Submitted 19:13: screen lanes 64107–64113 / 64114–64119, native 64120 (node09) and 64123 (node08), GSM8K evals 64121/64122 (reused
  X6 n4096 exports).

### A5 (2026-11-11 19:50 IST, user priority via the lead; escalated to absolute top priority ~19:55)
"The main table needs a per-stream-only row from the same 3-seed protocol as X6's both/fused dev results."
* **Per-stream-only seeds 43 and 44**: exactly X6's S2 recipe (16,384 trajectories, 6,144 updates, LR 1e-3; cell = e6_perstream's with
  only the seed changed, X6 naming `T1_mse25_n16384_e3_lr0.001_eq5perstream_x6s4{3,4}`; fit_x6 seed shims: Xavier init + epoch order),
  same instrumentation (both terms, grad norms → spikes), no checkpoint hook (`common_x6b.PS_SEEDS`, run through `fit_x6b.py`).
  Receipts `validation_x6b/fit_perstream_s4{3,4}_release.json`. Jobs 64125/64126 (node08, 2 GPUs each).
* **Dev evaluation of per-stream only s42/s43/s44** exactly as X6's dev evaluations (rows[0::4], 32 prompts × 4 tasks, canonical
  evaluator, greedy, cap 2,048, pass 0) through `x6s_eval.py` (X6's cohort marker), one job per task to cut wall time; s42 (T1o
  `e6_perstream` export, relayed + sha256-checked) on node09 like X6's s42 records (64127–64130), s43/s44 on node08 like X6's s43/s44.
* Native drafter timing on node08 split per task (64131–64134, start with the fits' GPUs freed); node09 native = 64120.
* Pending screen jobs (64108–64113, 64115–64119), `a_dyn` (64124) and the two GSM8K re-evaluations (64121/64122) were put on hold
  (`scontrol hold`, own jobs); the running screen fits 64107/64114 finish. 64123 (single-job native node08) was cancelled (replaced
  by the split jobs). Adding `PS_SEEDS` and the per-stream checkpoints changed `common_x6b.py`/`x6s_eval.py`, so all x6s keys were
  re-derived (native, per-stream s42, GSM8K n4096) with `audit_eval_x6s.py`; the running native node09 job 64120 uses the previous
  wrapper hash (identical evaluator, settings and prompts; its record is used as is).
* Hooked LR 1e-3 full reruns (A3/A4) are **bit-identical** to the T1o E6 runs: training-loss history (616 points) identical and
  export sha256 identical (both `0a910656…`, fused `2c583726…`); the checkpoint hook does not interfere.

### A6 (2026-11-11, operator handover; execution log of the A5 table, no design change)
* 19:30 IST: new operator (previous one stopped by accident) took over. 64127–64130 (per-stream s42 dev, node09) COMPLETED;
  native node09 64120 COMPLETED. **Copy-back race found:** every eval job copies the WHOLE node `x6s_eval/evaluations` folder
  with `cp -rn`, so a finishing job copied other jobs' in-flight partial records to `~/spec_decode/rebuttal/x6b/x6s_evals_node09/`
  (per-stream code 1/32, chat 9/32, native chat 26/32), which later copies cannot replace. The complete records were read
  directly from node09 `/tmp/.../x6s_eval/evaluations` (tar over ssh, read-only) into `x6b/node_copy/x6s_tmp_node09/`; the
  table uses only records with `complete` = true and 32 rows (node08 records will be read the same way into `x6s_tmp_node08/`).
* New file `aggregate_x6b_table.py` (A5 3×3 table; native from the same node as each record, prompt ids asserted equal;
  mean ± sample SD over seeds; spikes via `aggregate_x6.run_stats`, X6 S2 values for both/fused s43/s44).
* Per-stream s42 (vs native 64120): τ 7.427 / 6.290 / 4.891 / 2.684 (geo 4.976); × native 0.972 / 1.001 / 0.868 / 0.848 (HM 0.918);
  52 spikes (T1o E6 per-stream run). Reported to the lead.
* 19:49 IST: per-stream fits 64125 (s43) / 64126 (s44) COMPLETED (6,144 updates). Export sha256 s43 `84559703…`, s44 `8477dc4e…`.
  New helper `release_split_x6b.sh` (= release_round_x6b.sh's steps for the A5 split jobs): x6s keys released
  (`audit_eval_x6s.py`, logged in `audit/x6s_keys.jsonl`), `make_jobs_x6b.py --split perstream_s4{3,4}@node08=<sha>`, bundle
  `caaf8eff…` uploaded (sha256 checked); submitted 64145–64148 (s43 math/gsm/code/chat) and 64149–64152 (s44), node08.
* 19:51 IST, **additional user request via the lead (same-session timing):** speedups must come from timings made in the same session
  on the same node. New files only: `x6t_eval.py` (clone of `x6s_eval.py`: identical canonical evaluator, settings, cohort
  marker and prompts; own output tree `x6t_eval/` and own code hash, so no earlier key or record is touched; checkpoints = X6 S2
  both/fused s42–44 + per-stream s42–44), `audit_eval_x6t.py` (clone of `audit_eval_x6s.py`; keys from the audited 64068 contracts,
  logged in `audit/x6t_keys.jsonl`), `make_jobs_x6t.py` (one job per task). 32 keys released (native + 7 mapped × 4 tasks).
  Bundle `392e6d21…` uploaded to a temp name, sha256 checked, then moved in place (no partial read by a starting job).
  Submitted on node09: native 64154–64157, both s42 64158–64161, fused s42 64162–64165, per-stream s42 64166–64169; on node08:
  both s43 64170–64173, fused s43 64174–64177, both s44 64178–64181, fused s44 64182–64185. node08 native for the same session =
  64131–64134 (x6s, identical evaluator) running now with per-stream s43/s44. The Nov 10/11 X6 records and 64120/64127–64130
  are kept and reported next to the same-session numbers.
* 19:55 IST: CPU-only sleeper jobs 64186 (node08) / 64187 (node09) (1 CPU, 1 GB, no GPU) submitted so the nodes stay reachable by
  ssh (pam_slurm_adopt) after the last eval job ends; complete records are tar-read from the nodes' `/tmp/.../x6s_eval|x6t_eval/
  evaluations` (read-only). They are cancelled (own jobs) once the records are fetched. First same-session records: native GSM8K τ
  6.4371 on node08 (64132) and node09 (64155) = 64120's τ exactly (deterministic greedy decode).
* 20:25 IST: all same-session jobs COMPLETED (node09 64154–64169 19:51–20:22; node08 64170–64185 by 20:18; per-stream s43/s44 64145–64152
  and native node08 64131–64134 by ~20:05). Complete records tar-read into `x6b/node_copy/{x6s_tmp_node08,x6t_tmp_node09,x6t_tmp_node08}/`
  (all 44 complete, 32 prompts each); per-stream s43/s44 fit summary/instrumentation/sha256 copied to `x6b/node_copy/fits/perstream_s4{3,4}/`.
  Sleepers 64186/64187 cancelled (own jobs). `aggregate_x6b_table.py --same-session` and default (earlier timings) →
  `results/X6B_TABLE_{same_session,earlier}_20261111T202314.json`; `results/X6B_RESULTS.md` written (new file). τ identical across
  sessions in all 36 cells. Spikes per-stream s42/s43/s44 = 52/47/68. LR-screen jobs remain held (not released by this operator).
