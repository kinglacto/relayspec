# Mechanistic probes for the selected five-W AUF mapper

Status: code/scripts prepared in `experiments/dflash_fivew_probes_20260912/`, not launched. CPU algebra tests pass; GPU hook validation and paired-feature prerequisites remain before execution. Applies to GSM8K, KiCad and NanoCoder, using the fixed 4,096-example / 32-anchor / one-epoch AUF checkpoints. No automatic reuse of `interp.md`. Start with these checkpoints; keep any later scaling checkpoints separate.

## Architecture and questions

For five cached target-layer vectors h_i ∈ R^2560, frozen fusion blocks F_i ∈ R^(2560×2560), and learned W_i initialized to identity:

\[
z_0=\sum_iF_i h_i,\qquad z=\sum_i F_iW_i h_i,
\qquad u=\operatorname{RMSNorm}(z).
\]

The pinned drafter applies `hidden_norm(fc(target_hidden))`. All other draft weights are frozen. Define D_i=W_i−I and δ=z−z₀=Σ_i F_iD_i h_i. This decomposition is valid even though we trained full W directly: it does not imply that training used residual LoRA. At deployment, F_iW_i are folded into a single fusion weight.

Questions: Is the useful change low rank? Does it change direction or magnitude? Which target layers and fusion-sensitive directions matter? Does it undo the target adapter's shift, amplify it, or introduce another useful correction?

## Common experimental contract

- Freeze model/adapter/checkpoint hashes, tokenizer, prompt IDs, native controls, dtype, block size and decoding settings. Target always has its domain LoRA active in deployment evaluation.
- Use a fixed, training-only calibration cohort for covariance estimation, spectra, choosing candidate ranks and intervention parameters. Use identical token positions across paired feature measurements. No new target decoding is needed; paired base features, if missing, require teacher-forced prefill only.
- Evaluate live-capable interventions with the existing 128 prompts/domain and the existing vLLM correctness/timing contract. Check every output token and finish reason against the active-target reference. No accuracy gain is implied by acceptance.
- Report speedup vs native, summed request latency, mean accepted length including bonus, accepted/proposed fraction, trainable/stored parameters, original fitting time and probe preparation time. For additional retraining, report its time separately. Label inherited controls. Geometry alone is not evidence of a speed benefit.
- For native time T₀, full-mapper time T*, intervention time Tᵣ, retained latency reduction is
  \[
  R_r=\frac{T_0-T_r}{T_0-T_*}.
  \]
  The requested compression target is Rᵣ ≥ 0.98, not 98% of throughput or speedup. Undefined/uninformative when the full mapper has no reliable positive gain. Report paired-prompt bootstrap uncertainty; confirm boundary candidates with repeated timings, because a 2% margin on a small gain is easily timing noise. Reuse existing controls for screening; new repeated controls only for this decisive confirmation.
- Before each materially new intervention, run a bounded gate: identity/full-map endpoints, numerical equivalence of folded exports, finite tensors, representative short/long inputs and exact target agreement. Audit disagreements before scaling. Keep reproducibility evidence in validation files, without adding verbose preflight experiment logs.
- Calibration chooses candidates; the repeatedly examined 128 prompts provide exploratory mechanism evidence, not an independent generalization guarantee.

## 1. Rank: compress the whole map versus its learned change

**1A — requested whole-W test.** Compute FP32 SVD W_i=U_iΣ_iV_iᵀ and replace each W_i with its top-r truncation. Evaluate r=1 and 2 first. This deliberately removes most of the identity path; failure would not show that the learned correction needs high rank.

**1B — identity-preserving control.** SVD D_i=W_i−I and evaluate W_i^(r)=I+[D_i]_r. Start with r=1,2. Expand ranks geometrically (4,8,16,32,64,128,256,…,2560) only as needed, using calibration error to avoid a huge live grid; include the exact full endpoint. Refine around the smallest rank meeting the 98% criterion. Do not assume latency is monotonic in rank. Run both common-rank and, if useful, calibration-selected per-layer rank allocations.

For each construction, report weight error and **post-fusion activation error**, E||ΣF_i(W_i−W_i^(r))h_i||², plus post-RMSNorm error. Preserve cross-layer correlations by evaluating actual concatenated examples. A singular-value energy percentage is not a retained-speedup percentage.

**Optional targeted extension:** if weight SVD predicts live behavior poorly, form C_i=E[h_i h_iᵀ] and examine F_iD_i C_i^(1/2). This measures the correction in data-supported, fusion-weighted coordinates. Treat regularized inverse/pseudoinverse reconstructions as distinct interventions, and document the regularization.

Fold every static variant into the same dense fusion for fair mechanistic timing. Such timing tests preserved drafting quality; it does not demonstrate a faster low-rank inference kernel. Report factor storage separately. Post-hoc compression of a trained full W is also distinct from training the earlier five-BA replacement from scratch.

## 2. RMSNorm: direction versus magnitude

Use the actual learned RMSNorm weights g and epsilon:
\[
N(z)=g\odot z/\sqrt{\|z\|^2/d+\epsilon}.
\]

For each token, decompose δ into its radial component relative to z₀ and the orthogonal remainder:
\[
\delta_\parallel=\frac{\delta^Tz_0}{\|z_0\|^2+\epsilon_p}z_0,
\qquad\delta_\perp=\delta-\delta_\parallel.
\]

Measure pre/post-norm angular changes, norm ratios, and exact normalized perturbations. Compare these with the local Jacobian
\[
J_N(z_0)=\operatorname{diag}(g)\left(I/s-z_0z_0^T/(d s^3)\right),
\quad s=\sqrt{\|z_0\|^2/d+\epsilon}.
\]

Live interventions: z₀+δ_parallel and z₀+δ_perp, with full and identity endpoints. Include positive scalar rescaling as an invariance check; RMSNorm is only approximately scale-invariant with epsilon. Record sign reversals/near-zero norms rather than assuming all radial changes disappear.

These input-dependent decompositions need a runtime hook. Benchmark full/identity through the same hook to quantify overhead; show actual end-to-end latency and acceptance. Do not present an offline cached-state replay as deployment speedup.

## 3. Fusion-sensitive subspaces and which layers matter

Do not compare complete column/row spaces of full-rank square F_i and W_i: those overlaps can be trivially one.

Use leading right singular subspaces of F_i (directions in its input space) and leading **left** singular subspaces of D_i (directions it emits). For orthonormal bases Q_F,Q_D of equal dimension k, report principal-angle cosines and overlap ||Q_FᵀQ_D||_F²/k. Contrast with seeded random subspaces of the same dimension. Also report ||F_iD_i||_F and activation-weighted effects; account for poorly conditioned F_i.

Causal test: project correction outputs with P=Q_FQ_Fᵀ, giving W_i=I+PD_i or I+(I−P)D_i. Evaluate leading-subspace and complementary corrections, folded into fusion. Select k from calibration spectra, not favorable evaluation results.

First run five leave-one-layer-out interventions W_i←I to identify which matrices drive gains. If effects concentrate, test only the strongest layer alone. Compare summed individual correction energies with the energy of their sum to expose cancellation; leave-one-out effects are not additive causal attributions.

## 4. Alignment with the target LoRA's actual feature shift

Directly comparing mapper W to target LoRA BA matrices across unrelated modules is not meaningful. Instead, teacher-force the **same active-target-generated token IDs** through base and adapted targets to obtain paired h_i^base,h_i^LoRA. Base forward passes here are diagnostic references, never the deployed target.

In the common fused coordinate system, define
\[
t=\sum_i F_i(h_i^{LoRA}-h_i^{base}),\quad
\delta=\sum_i F_i(W_i-I)h_i^{LoRA}.
\]

Measure tokenwise cos(δ,t), norm ratios, centered cross-covariance, principal angles of dominant correction/shift subspaces, and the corresponding effects after RMSNorm. Negative cosine supports local compensation, positive cosine amplification; neither proves recovery of base representations or explains acceptance by itself. Use within-domain shuffled-token controls and stratify by layer/position without choosing only favorable strata.

Project δ parallel/perpendicular to t. Evaluate both interventions for causal acceptance effects. Exact t requires base-target features: **any live timing must include the additional base-model computation**. Label it a diagnostic two-model pipeline; it is not a deployable mapper speed claim. Offline projections may screen candidates but have no standalone latency claim. If too costly, prioritize the geometry and the deployable intervention below rather than hiding the extra cost.

Fit a fixed projector onto the dominant t-subspace using training-only paired features. Then project each correction with this fixed projector and its complement. These interventions fold into fusion and can be evaluated at normal deployment cost. They test a global shift subspace, not exact tokenwise perpendicularity.

## 5. Why five-W trains better than full fusion ΔF

The effective block is G_i=F_iW_i=F_i+F_i(W_i−I). If F_i is invertible, unrestricted W_i and unrestricted additive ΔF_i express the same linear maps. Check singular values and numerical conditioning before asserting equivalence; a singular F_i restricts the attainable output space. Thus a performance difference need not imply greater expressivity.

**Exact reparameterization control:** take a fitted five-W checkpoint and export ΔF_i=F_i(W_i−I), without retraining. Compare the effective fusion weights in FP32 and BF16, outputs, acceptance and live speedup against its original folded export. This should preserve behavior up to arithmetic/export effects; do not interpret export-rounding differences as a learned mechanism. Both use the same inference graph.

**Optimization probe:** for plain SGD, with H_i=∂L/∂G_i,
\[
\Delta G_i=-\eta F_iF_i^\top H_i.
\]
Five-W therefore induces a fusion-dependent preconditioner in effective-weight coordinates. This identity does not apply unchanged to AdamW: elementwise moment normalization is coordinate-dependent. At identical effective weights, use identical cached batches, sampled anchors and labels to compare the actual AdamW update directions/magnitudes in G coordinates for W and ΔF parameterizations. Report cosine, norm, alignment with F_i's singular directions, and short-trajectory loss/acceptance diagnostics. Distinguish first-step experiments with zero optimizer state from resumed-training experiments with inherited moments.

Only if those diagnostics support an explanation, run one matched fusion-update control designed to reproduce or approximate the induced update. Exact reproduction must also transform/retain the W-space optimizer state; applying F_iF_iᵀ alone is an SGD-inspired control, not an exact Adam reproduction. Keep seed, data, anchors, steps, initialization and objective matched. Any new fit requires separate explicit launch scope and the normal validation gate.

**Speed requirement:** benchmark the exact reparameterized export and any trained control on all128 prompts/domain, reporting native-relative speedup, five-W-relative speed, acceptance, exact agreement and fitting time. Gradient geometry has no standalone speedup; link it to those measured checkpoints. A single matched seed can suggest an optimization explanation, not establish its universality.

## 6. Correction-strength intervention

For each fitted bank, construct
\[
W_i(\alpha)=I+\alpha(W_i-I),\qquad
\alpha\in\{0,0.5,1,1.5,2\}.
\]
Use one common α across the five matrices first. α=0 is native fusion and α=1 is the fitted mapper. Fold static variants into fusion; reuse compatible existing endpoints, checking export identity. No retraining.

Measure live latency, native-relative speedup, retained latency reduction R, acceptance and exact reference agreement for each α/domain. Plot these against α alongside correction norms before/after RMSNorm. An apparent optimum away from1 motivates a later calibration-only tuning study; selecting α on the existing evaluation prompts is exploratory, not a confirmed performance improvement. Do not launch a large per-layer α grid unless a clear specific hypothesis warrants it.

## 7. Cross-domain mapper-bank swaps

Hold the deployed target LoRA, prompts and generation settings fixed; change only which fitted five-W bank is used. Evaluate the full3×3 target-domain/source-mapper matrix: three matched banks (reuse compatible measurements) and six mismatched pairs. Native drafting is each target's own reference baseline. Verify common dimensions, frozen fusion provenance, feature-layer order and compatible export conventions before swapping.

For every pair report live speedup vs that target's native drafter, speed relative to its matched mapper, acceptance, exact active-target output agreement, bank parameter count and inherited bank fitting time. Include retained latency reduction relative to the matched mapper where its gain is positive. Never compare against the source domain's native timing. No target adapter swaps and no retraining.

Transfer would support a shared useful correction; matched-only gains would support target/workload specificity. Because each domain couples a target LoRA with a workload, this matrix alone cannot separate target-adapter dependence from workload dependence. Do not claim that it does.

## Execution order and boundaries

1. Audit/checkpoint inventory; compute spectra, paired feature geometry if available, and normalization statistics.
2. Whole-W r1/r2 plus identity-preserving r1/r2; adaptive rank search toward 98% retention.
3. Layer removals, selected fusion-subspace projections, radial/tangential RMSNorm interventions.
4. Target-shift subspace interventions and, only if justified, the explicitly costed tokenwise diagnostic.
5. Exact reparameterization control and correction-strength sweep; cross-domain bank swaps.
6. Optimization diagnostics, followed by a separately scoped matched training control only if supported.

The primary probes require no new mapper training. Section5 includes an optional, separately scoped training control. No score(input)×mean replacement, no automatic full `interp.md` sweep. All three domains are included; use staged candidate selection to control the number of live evaluations. Stop interpreting a probe if its baseline/export/runtime checks fail. Keep negative results. Final report must distinguish measured facts, causal intervention evidence and explanatory hypotheses.

## Reporting rule for every probe

Every live-capable intervention must report measured speedup and acceptance, not only CE, spectra or energy. Static exports use the same normal vLLM inference graph; dynamic hooks and additional target forwards include and disclose their overhead. Pure geometry/gradient diagnostics are labelled “speedup not applicable” and tied to a live intervention where possible; never manufacture a speed multiplier from energy retention. Report all tested variants, including negative results, with checkpoint provenance, original training time, any additional fit time and probe preparation/evaluation cost.
