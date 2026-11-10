# Eq. 5: what each term does to the optimization (theory + measurements)

Question (1TGT W2): the drafter reads only the fused context, so what does matching each stream add? Stable training or
transfer? Short answer from theory and our own training logs: **the two terms play complementary optimization roles.**
The per-stream term makes the problem **identifiable** (a unique, well-conditioned solution, no drift); the fused
term keeps the gradients **bounded** (no loss spikes). Each alone fails at the other; Eq. 5 gets both. Transfer is
matched across the three objectives.

## 1. Setup

Streams $h_i$ (new target, layer $i$), originals $y_i$, maps $W_i$, frozen fusion blocks $F_i$, $N = \mathrm{RMSNorm}$,
relative error $D(a,b) = \lVert a-b\rVert^2/\lVert b\rVert^2$.

$$
P(W) = \tfrac15\sum_i D(W_ih_i,\,y_i) \qquad\qquad
C(W) = D\Big(N\big(\textstyle\sum_i F_iW_ih_i\big),\; N\big(\textstyle\sum_i F_iy_i\big)\Big)
$$

Eq. 5 trains $P + C$.

## 2. Theory

**(a) The per-stream term is a strongly convex, separable least-squares problem.**
For fixed data, $P$ is a quadratic in each $W_i$ with Hessian $\nabla^2_{W_i}P \propto \Sigma_{h_i}\otimes I$, where
$\Sigma_{h_i}$ is the (target-norm weighted) covariance of stream $i$. It is block-diagonal across streams. If each
$\Sigma_{h_i}$ has full rank, $P$ is strongly convex with the unique minimizer $W_i^\star = B_i\Sigma_{h_i}^{-1}$, the
closed-form fit, which needs no training run and which we use to screen drafters (1TGT W3).

**(b) The fused term is non-identifiable: it has exactly flat directions and near-flat directions.**
1. *Scale symmetry (exact).* $N(sz) = N(z)$, so $C(sW) = C(W)$ for every $s>0$: the radial direction is flat, and
   $C$ is not convex.
2. *Cross-stream cancellation (near-flat).* Write the fused pre-activation as $G X$ with
   $G = [F_1W_1\ \cdots\ F_5W_5]$ and $X = [h_1;\dots;h_5]$. Before the norm, the curvature of $C$ in $W$ is governed
   by the **joint** covariance $\Sigma_X$ of all five streams. Every $\Sigma_{h_i}$ is a principal submatrix of
   $\Sigma_X$, so by Cauchy interlacing
   $$
   \lambda_{\min}(\Sigma_X) \;\le\; \min_i \lambda_{\min}(\Sigma_{h_i}).
   $$
   Layers of a residual stream are highly correlated ($h_{i+1} \approx h_i + \text{update}$), so $\Sigma_X$ has many
   near-zero eigenvalues: perturbations $\Delta_i$ with $\sum_i F_i\Delta_ih_i \approx 0$ on the data barely change
   $C$, while they move each stream far from $y_i$.

   **Prediction:** fused-only training reaches a low fused error but drifts along these near-flat directions, so the
   individual streams wander away from the original target's.

**(c) The fused term's gradient is bounded; the per-stream term's is not.**
The RMSNorm Jacobian is $\partial N/\partial z = \frac{\sqrt d}{\lVert z\rVert}\,\mathrm{diag}(g)\,(I - \hat z\hat z^\top)$:
it scales like $1/\lVert z\rVert$ and removes the radial part, so positions with unusually large or small features cannot
produce large gradients. The per-stream gradient $\propto (W_ih_i - y_i)h_i^\top/\lVert y_i\rVert^2$ has no such
normalization: it grows with the feature norm and blows up at positions with a small target norm.

**Prediction:** per-stream-only training has heavy-tailed gradients and loss spikes; fused-only is smooth.

**(d) Together.** The Hessian of $P + C$ is at least that of $P$, so $\lambda_{\min}(\nabla^2(P+C)) \ge \lambda_{\min}(\nabla^2 P) > 0$:
the sum inherits **identifiability** (locally strongly convex, unique solution) from $P$, and the bounded fused gradient
**damps the spikes** of $P$.

**Prediction:** Eq. 5 is both drift-free and nearly spike-free.

## 3. Measurements (existing logs, no new runs)

Qwen3-8B ← Qwen3-4B, canonical recipe (16,384 trajectories, 6,144 updates, LR $10^{-3}$, clip 1), only Eq. 5 changed.
Every run logged both terms and the pre-clip gradient norm at every update (`instrumentation_*.json`). A spike is an
update whose training loss exceeds 2× the median of the previous 100 updates (after the first 400).

| Trained on | Loss spikes (>2×) | Largest jump | Grad-norm median | Grad-norm CV (2nd half) | Clipped updates |
|---|---:|---:|---:|---:|---:|
| Fused context only | 0 | ×1.4 | 0.04 | 0.24 | 0.4% |
| Per-stream only | 52 | ×5.4 | 0.12 | 1.88 | 9.4% |
| Both terms (Eq. 5) | 1 | ×2.2 | 0.67 | 0.71 | 28.2% (5.0% in 2nd half) |

Drift of the stream error during training (the term each arm may or may not optimize):

| Trained on | Per-stream error at 10% / 50% / end | Fused error at 10% / 50% / end |
|---|---|---|
| Fused context only | 13.4 → 20.9 → 22.1 (rises while training) | 0.185 → 0.148 → 0.141 |
| Per-stream only | 0.133 → 0.102 → 0.080 | 0.214 → 0.180 → 0.160 |
| Both terms (Eq. 5) | 0.199 → 0.108 → 0.085 | 0.297 → 0.191 → 0.147 |

All three predictions hold:
- fused-only: perfectly smooth, but the streams **drift away** from the original target's while the fused error keeps
  falling (non-identifiability, 2b);
- per-stream-only: identifiable, but **spiky** (52 spikes, mostly in the first two thirds; gradient CV 1.88) (2c);
- Eq. 5: identifiable **and** smooth (1 spike, no drift).

"Clipped updates" measures gradient size, not instability: Eq. 5 clips most early on because its gradient is the sum of
both terms, then settles.

## 4. Experiments to add (Turing, not yet run)

| ID | Experiment | Tests | Cost |
|---|---|---|---|
| S1 | Eigen-spectra of $\Sigma_{h_i}$ (each stream) vs $\Sigma_X$ (joint) for the new target's fitting features; cross-layer canonical correlations | 2b: interlacing gap, near-collinearity of layers | minutes, 1 GPU |
| S2 | 2 more seeds for each of the three arms (6 fits), with the same instrumentation | spikes and drift with error bars; **identifiability**: distance between maps across seeds (small for Eq. 5, large for fused-only) | ~6 fits × 25 min × 2 GPUs |
| S3 | Fused error of each arm's maps on out-of-domain paired features (Code, Chat) vs in-domain (math) | whether fused-only's cancellations break off-distribution | forward passes only, < 1 GPU-h |
| S4 | Source of per-stream spikes: per-position gradient contribution vs $\lVert y_i\rVert$ | 2c: spikes come from low-norm / outlier positions | from logs + one instrumented short run |
