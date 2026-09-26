# Same-domain closed-form feature baseline

This package implements Expansion E3 after its scope was changed on 24
September 2026.  It compares the canonical iterative five-map reconstruction
fit with a deterministic weighted least-squares solution on the **same-domain**
CodeAlpaca and Chat training cohorts for T1, T2 and T4.

The solved objective is only the five-stream feature term

$$
\frac{1}{5B}\sum_{b=1}^{B}\frac{1}{|S_b|}\sum_{t\in S_b}
\sum_{i=1}^{5}
\frac{\lVert W_i x_{bti}-y_{bti}\rVert_2^2}
{\lVert y_{bti}\rVert_2^2+10^{-6}}.
$$

It does not solve the nonlinear post-fusion RMSNorm context term used by the
selected iterative MSE recipe.  Each stream is solved as

$$
W_i=C_iA_i^\dagger,
\qquad
A_i=\sum a_{bti}x_{bti}x_{bti}^{\mathsf T},
\qquad
C_i=\sum a_{bti}y_{bti}x_{bti}^{\mathsf T}.
$$

The global constants $1/B$ and $1/5$ do not change the minimizer.  Statistics
and the eigensolve use FP64 with TF32 disabled.  The five maps are folded into
the frozen DFlash fusion matrix before evaluation, so deployment adds no new
kernel.

## Frozen scope

- Pairs: T1, T2 and T4.
- Domains: CodeAlpaca and Chat.
- Training examples: the exact released 16,384-example same-domain cohort for
  each pair/domain.
- Features: canonical 25% deterministic prompt-plus-response positions.
- Evaluation: the exact fixed 128-prompt same-domain confirmation cohort,
  Transformers BF16 SDPA, greedy, 2,048 maximum new tokens.
- Controls: reuse the already completed compatible same-domain iterative,
  native and AR measurements.  Do not rerun them.

There are six deterministic solves and six mapped evaluation cohorts.  A full
evaluation receives three timing passes.  No optimizer seed, initialization,
epoch, or learning rate exists for the closed-form fit.

## Data boundary

The completed T1 full same-domain feature tensors were deleted after the
iterative study.  The raw T1 same-domain rollouts, released cohort, manifests
and results remain.  A full T1 solve therefore requires **feature recapture
only** from those saved rollouts.  It must not regenerate responses or change
the cohort.  T2/T4 use their target-specific same-domain paired features.

Bounded solver checks use the retained, already audited same-domain preflight
features for all six cases.  This validates the objective, dimension ordering,
rank handling, export folding and evaluation plumbing without representing a
scientific result.

## Entry points

- `build_manifest.py`: binds either retained preflight features or released
  full same-domain features to an explicit manifest.
- `recapture_t1.py`: full-stage-gated feature-only recapture from the retained
  T1 same-domain rollouts; it has no rollout-generation path.
- `regression.py`: streams sufficient statistics, solves all five maps, and
  exports the folded fusion matrix.
- `diagnose.py`: measures the feature term and the omitted nonlinear frozen-
  fusion/RMSNorm context term at the closed-form solution.
- `evaluate.py`: evaluates only the closed-form mapped checkpoint on the fixed
  same-domain heldout; existing controls are reused.
- `audit_preflight.py`: checks provenance, shapes, finite values, objective
  reconstruction, normal-equation residuals and folding equivalence.
- `test_cpu.py`: independent small weighted least-squares references.
- `render_jobs.py`: renders, but does not submit, bounded and full Slurm jobs.

`execution_policy.json` authorizes the full deterministic solves after the
bounded outputs were machine checked, manually reviewed and explicitly
released on 24 September 2026. Full mapped evaluation was subsequently
authorized, but every exact full checkpoint remains blocked until its own
eight-prompt machine and manual release artifact exists.

## Bounded gate result

The gate completed on 24 September 2026. Independent CPU references passed;
all six full-width solver/export preflights, all six feature/context objective
diagnostics, and all six eight-prompt mapped decode preflights passed. The 48 bounded outputs cover one-token, short
truncation, natural-stop and 2,048-cap cases and were manually reviewed with
zero unresolved discrepancies. The first audit correctly stopped on a
near-zero-loss tolerance issue, and the first T4 decode attempt stopped on a
missing canonical module path; both causes and clean reruns are recorded in
`validation/preflight_release.json`. Neither changed a solver output or
scientific result. The full-solve policy flag was enabled only after this gate
and explicit user authorization. Evaluation was authorized separately and is
released checkpoint by checkpoint after the exact-checkpoint gate.
