# Causal analysis of learned context steering

This separate analysis uses the completed Math/KiCad steering checkpoints. It introduces no further gradient training or target generation; two rank-one reader controls are calibrated analytically on cached training features. All labels and cached hidden states come from the actual adapted targets.

**Design.** Reuse 32 length-stratified held-out prefixes/domain and up to 8 evenly spaced response anchors/prefix, scoring 15 draft positions per anchor. These inherited diagnostic caches retain at most 4,096 response tokens, even though the live KiCad benchmark allows 8,192. Selection uses 32 uniformly spaced ranks in original response-length order, with group ID breaking ties. This intentionally fixed-prefix sample is not the live verifier’s visitation distribution. Every intervention is added before the original RMSNorm; the drafter body, output head, target features and labels are held fixed. Analytic geometry uses FP32 F₀h. Scoring adds each FP32 correction to the model’s BF16 fusion output and converts back to BF16 before the original RMSNorm. Small rounding effects can therefore remain in nominally radial controls. These counterfactual corrections are not claims of live speedup.

For the independently fitted fusion let $c(h)=BAh$ and training-only mean $μ=E_{train}[c(h)]$. For combined training let $c_c(h)=B_cA_ch$ and $b_c$ be its learned bias. We compare native, fusion, μ, c−μ, learned bias b, 0.5b, 2b, −b, three signed coordinate permutations, the other domain’s bias rescaled to||b||, c_c+b_c, b_c alone and c_c alone. Cross-domain vectors use only training data.

For $u=F_0h$, decompose $b=b_\parallel+b_\perp$, with $b_\parallel=u(u^Tb)/(u^Tu)$ at each token. The original normalization is $N(u)=g\odot u/r$, $r=\sqrt{\|u\|^2/d+\epsilon}$, $d=2560$. Its exact Jacobian action is

$$J_N(u)b=\frac{g}{r}\odot\left(b-\frac{u(u^Tb)}{d r^2}\right).$$

We compare the actual normalized shift N(u+b)−N(u) against this linearization and separately apply radial-only and tangent-only bias. A constant pre-normalization vector therefore can induce an input-dependent direction change after normalization; it need not correspond to restoration of base-model features. Centered FP64 finite differences (step 1e-4, relative tolerance 1e-5) validate the FP32 analytic Jacobian on bounded real examples. Radial suppression is a local statement: a finite radial perturbation that makes 1+(uᵀb)/(uᵀu) negative flips the direction. We record such sign crossings and the full-bias linearization error instead of assuming the small-perturbation approximation holds.

**Results.** Token CE and top1 pool eligible labels; fixed-prefix accepted draft length counts consecutive correct proposals, excluding the verifier token. This is distinct from live τ.

| Domain / intervention | CE | Top1 % | Fixed-prefix draft length | All15 % |
|---|---:|---:|---:|---:|
| math/random_rowspace_reader | 1.9975 | 51.77 | 5.1484 | 7.91 |
| math/constant_reader | 1.9814 | 51.65 | 5.1719 | 7.91 |
| math/reader_residual | 2.7740 | 49.24 | 4.7930 | 7.44 |
| math/svd1 | 1.9860 | 52.15 | 5.1445 | 8.37 |
| math/native | 3.0737 | 47.16 | 4.6875 | 6.98 |
| math/fusion | 1.8730 | 53.79 | 5.3125 | 9.77 |
| math/fusion_mean | 1.9904 | 51.89 | 5.1641 | 7.91 |
| math/fusion_centered | 2.7506 | 49.42 | 4.8359 | 7.44 |
| math/bias | 2.4139 | 50.04 | 4.8711 | 7.91 |
| math/bias_half | 2.6951 | 48.92 | 4.7500 | 7.91 |
| math/bias_double | 2.1260 | 50.70 | 4.9062 | 6.98 |
| math/negative_bias | 4.0568 | 44.40 | 4.4375 | 6.51 |
| math/cross_bias_norm_matched | 2.8256 | 48.14 | 4.7188 | 8.37 |
| math/combo | 1.8720 | 53.79 | 5.3398 | 10.23 |
| math/combo_bias_only | 3.0268 | 47.37 | 4.6875 | 6.98 |
| math/combo_residual_only | 1.8728 | 53.70 | 5.2773 | 8.84 |
| math/radial_bias | 3.0736 | 47.22 | 4.6953 | 6.98 |
| math/tangent_bias | 2.4137 | 49.99 | 4.8750 | 7.91 |
| math/permuted_bias_10 | 3.1098 | 47.16 | 4.7266 | 7.91 |
| math/permuted_bias_11 | 3.0548 | 47.61 | 4.7344 | 6.98 |
| math/permuted_bias_12 | 3.0768 | 47.13 | 4.7070 | 8.37 |
| kicad/random_rowspace_reader | 1.4527 | 68.87 | 7.8438 | 29.46 |
| kicad/constant_reader | 1.4326 | 69.49 | 7.8398 | 31.25 |
| kicad/reader_residual | 1.6665 | 67.75 | 7.4336 | 26.79 |
| kicad/svd1 | 1.4409 | 69.10 | 7.8867 | 33.93 |
| kicad/native | 2.1279 | 61.47 | 6.3633 | 13.39 |
| kicad/fusion | 1.3409 | 71.85 | 8.3359 | 43.75 |
| kicad/fusion_mean | 1.4441 | 69.28 | 7.8906 | 31.70 |
| kicad/fusion_centered | 1.6509 | 67.87 | 7.4805 | 27.23 |
| kicad/bias | 1.6889 | 67.28 | 7.3477 | 23.66 |
| kicad/bias_half | 1.8324 | 64.98 | 6.9688 | 18.75 |
| kicad/bias_double | 1.6219 | 66.51 | 7.3203 | 21.43 |
| kicad/negative_bias | 3.1794 | 51.59 | 5.1094 | 4.91 |
| kicad/cross_bias_norm_matched | 1.9988 | 62.21 | 6.5156 | 15.62 |
| kicad/combo | 1.3399 | 71.79 | 8.3320 | 43.75 |
| kicad/combo_bias_only | 2.0882 | 62.18 | 6.5195 | 14.29 |
| kicad/combo_residual_only | 1.3421 | 71.88 | 8.3594 | 44.20 |
| kicad/radial_bias | 2.1272 | 61.65 | 6.4375 | 13.84 |
| kicad/tangent_bias | 1.6883 | 67.07 | 7.3047 | 23.21 |
| kicad/permuted_bias_10 | 2.1647 | 61.26 | 6.4336 | 12.50 |
| kicad/permuted_bias_11 | 2.1686 | 61.11 | 6.4414 | 13.39 |
| kicad/permuted_bias_12 | 2.1339 | 61.32 | 6.3242 | 12.50 |

| Domain | Cos(b, μ) | Fusion mean energy % | Combined mean energy % | Radial bias energy % | RMS linearization relative error, median |
|---|---:|---:|---:|---:|---:|
| math | 0.5781 | 92.61 | 92.60 | 0.17 | 0.0138 |
| kicad | 0.4271 | 90.33 | 90.13 | 0.23 | 0.0173 |

**Does the matrix read an almost constant feature?** Let Q be an orthonormal basis of the fitted A row space and z=Qᵀh. On the same 32 training examples used for μ, estimate m=E[z] and C=Cov(z), then solve

$$q=\frac{(C+\lambda I)^{-1}m}{m^T(C+\lambda I)^{-1}m},\quad\lambda=\max(10^{-8},0.01\,\mathrm{tr}(C)/56).$$

This minimizes $q^TCq+\lambda\|q\|^2$ subject to $q^Tm=1$. Using an orthonormal basis avoids dependence on arbitrary rescaling of the LoRA factors. The extracted rank-one correction is $c_{reader}(h)=\mu\,q^TQ^Th$. We compare it, its residual $c-c_{reader}$, the fixed μ correction, and the original leading-SVD rank-one correction. This is closed-form calibration on cached training features, with no new CE fitting or model forward. Its held-out variability tests whether the learned input subspace supports an approximately constant scalar; low variability alone does not establish predictive importance.

| Domain | Reader held-out mean | Reader held-out CV | SVD1 input scalar CV | CPU calibration seconds |
|---|---:|---:|---:|---:|
| math | 0.9730 | 0.1313 | 0.2637 | 0.65 |
| kicad | 1.0142 | 0.1008 | 0.3157 | 9.34 |

A matched random-rowspace control draws a Gaussian 12,800×56 matrix (seed 20260909), orthonormalizes it, and fits the same minimum-variance reader on the same training rows. Its output direction remains μ. This separates the ability to read a constant from generic feature anisotropy versus the learned input subspace.

| Domain | Learned-rowspace reader CV | Random-rowspace reader CV |
|---|---:|---:|
| math | 0.1313 | 0.1912 |
| kicad | 0.1008 | 0.2042 |

Mean-energy fraction is $\|\sum_t c_t\|^2/(n\sum_t\|c_t\|^2)$ on response positions. Weight spectra use singular values of BA via thin QR, avoiding conclusions that depend on arbitrary rescaling of A and B. Geometry pools all response positions, while CE scores the fixed anchor sample. Mean-energy dominance and low matrix rank are different statements.

The combined-fit loss interaction is $I=L(c_c+b_c)-L(b_c)-L(c_c)+L(0)$. Negative I indicates superadditive loss reduction on these fixed prefixes; it is not a causal attribution of uniquely identifiable parameters, because constant and matrix components can compensate for one another.

math: mean per-prefix interaction I=0.04618.

kicad: mean per-prefix interaction I=0.03742.

![Fixed-prefix causal effects](../experiments/dflash_steering_causality_20260909/results/causal_effects.png)


| Domain / intervention | Retained fusion CE gain % | CE reduction vs native, paired 95% interval |
|---|---:|---|
| math/constant_reader | 91.0 | 1.0923 [0.8995, 1.2978] |
| math/random_rowspace_reader | 89.6 | 1.0762 [0.8829, 1.2794] |
| math/reader_residual | 25.0 | 0.2997 [0.1913, 0.4216] |
| math/svd1 | 90.6 | 1.0877 [0.8960, 1.2909] |
| math/fusion_mean | 90.2 | 1.0833 [0.8896, 1.2877] |
| math/fusion_centered | 26.9 | 0.3231 [0.1855, 0.4717] |
| math/bias | 55.0 | 0.6598 [0.5514, 0.7756] |
| math/combo | 100.1 | 1.2017 [0.9807, 1.4335] |
| math/radial_bias | 0.0 | 0.0001 [-0.0024, 0.0027] |
| math/tangent_bias | 55.0 | 0.6600 [0.5514, 0.7755] |
| math/cross_bias_norm_matched | 20.7 | 0.2481 [0.1777, 0.3280] |
| kicad/constant_reader | 88.3 | 0.6952 [0.5834, 0.8130] |
| kicad/random_rowspace_reader | 85.8 | 0.6752 [0.5638, 0.7919] |
| kicad/reader_residual | 58.6 | 0.4614 [0.3672, 0.5639] |
| kicad/svd1 | 87.3 | 0.6869 [0.5675, 0.8135] |
| kicad/fusion_mean | 86.9 | 0.6838 [0.5736, 0.7999] |
| kicad/fusion_centered | 60.6 | 0.4770 [0.3819, 0.5806] |
| kicad/bias | 55.8 | 0.4390 [0.3523, 0.5315] |
| kicad/combo | 100.1 | 0.7880 [0.6523, 0.9311] |
| kicad/radial_bias | 0.1 | 0.0007 [-0.0012, 0.0028] |
| kicad/tangent_bias | 55.9 | 0.4395 [0.3530, 0.5322] |
| kicad/cross_bias_norm_matched | 16.4 | 0.1291 [0.0971, 0.1644] |

Retained CE gain is (L_native−L_intervention)/(L_native−L_fusion). Intervals resample the 32 complete prefixes 10,000 times, seed 20260909, preserving within-prefix anchor dependence. They describe this exploratory, length-stratified diagnostic sample and do not replace a new independent evaluation.

| Domain / rank-one control | CE excess over full fusion | Paired 95% interval |
|---|---:|---|
| math/constant_reader | 0.1084 | [0.0656, 0.1564] |
| math/random_rowspace_reader | 0.1245 | [0.0807, 0.1727] |
| math/svd1 | 0.1131 | [0.0721, 0.1530] |
| kicad/constant_reader | 0.0917 | [0.0527, 0.1372] |
| kicad/random_rowspace_reader | 0.1118 | [0.0705, 0.1587] |
| kicad/svd1 | 0.1000 | [0.0615, 0.1517] |

Positive CE excess means worse loss than full fusion. A confidence interval crossing zero is not an equivalence test.

| Domain | Minimum finite radial scale | Radial sign crossings % |
|---|---:|---:|
| math | 0.99871 | 0.00000 |
| kicad | 0.99769 | 0.00000 |

**Prior-art boundary.** Bias and representation adaptation are established: [BitFit](https://aclanthology.org/2022.acl-short.1/), [RED](https://arxiv.org/abs/2402.15179), and [ReFT](https://arxiv.org/html/2404.03592v3). This study tests a specific DFlash interface mechanism and its separately measured inference benefit. It does not establish novelty of bias tuning or semantic meaning for a learned direction. The random-rowspace control uses one declared seed.

**Interpretation.** The training-mean correction retains 90.2% of fusion’s fixed-prefix CE reduction on Math and 86.9% on KiCad. A calibrated rank-one reader retains 91.0% and 88.3%; a reader calibrated in an independent random subspace still retains 89.6% and 85.8%. Thus reading an approximately constant scalar is partly a generic property of the feature distribution, not evidence by itself that the learned input subspace encodes a special skill. The learned subspace gives a steadier scalar, but every rank-one control has significantly higher CE than full fusion in the paired intervals above.

The residual after subtracting the mean still reduces CE, especially on KiCad. Mean and residual effects are nonlinear and cannot be added as independent percentages. In the jointly fitted model, the matrix component alone retains essentially all the CE gain, whereas its explicit bias alone retains only 3.9%/5.0%. The positive interaction values indicate overlapping rather than superadditive benefit in this decomposition.

Reversing the bias is harmful, signed permutations mostly remove its benefit, and a norm-matched bias from the other domain transfers only a small part of the gain. Direction therefore matters in these controls. Doubling the separately fitted bias improves CE but does not reliably improve fixed-prefix acceptance, further separating loss reduction from accepted length.

Radial-only CE changes are indistinguishable from zero here, while tangent-only bias tracks full bias. However, only 0.17%/0.23% of the learned bias energy is radial to begin with. This control and the analytic Jacobian are consistent with directional steering; they do not isolate RMSNorm as the cause of the method’s benefit. BF16 rounding can change individual argmax decisions even when aggregate CE barely moves. A no-normalization counterfactual was not tested.

| Domain | Top-two singular-direction weight energy, fusion % | Joint-fit matrix % |
|---|---:|---:|
| math | 99.924 | 99.926 |
| kicad | 98.460 | 98.399 |

Weight-energy concentration, correction mean energy, retained CE reduction and retained live speed are distinct quantities. For example, the constant mean retains about 90%/87% of the CE improvement here but only about 62%/71% of the incremental live speed improvement in the standalone study. This supports a largely constant steering mechanism with useful residual adaptation, not equivalence to full fusion or an identified semantic capability.

**Limits and reproduction.** This is exploratory analysis on the previously defined diagnostic prefixes, not an independent test set or proof of semantic meaning for an individual direction. probe.py contains all interventions and the analytic Jacobian; collect.py defines every aggregate. setup/protocol.json fixes conditions and data scope. results/{domain}.json retains every anchor, label/prediction ID, validity mask, CE, margin and prefix outcome, together with checkpoint hashes. Representative canonical-CE, finite-difference and decomposition checks precede all 32-prefix probes. Live speed and fitting costs belong to the separate [steering comparison](2026-09-09_dflash_steering.md), not this report.

**Measured allocation cost.** 0.0311 GPU-hours, including startup and validation. All study jobs are terminal; cross-study peak was 4 GPUs. Allocation details are in `experiments/dflash_steering_causality_20260909/results/resources.json`. Existing feature caches remain available.
