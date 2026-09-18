# What the drafter interface learns: evidence and a theoretical foundation

Mechanistic synthesis of the completed reports through 11 September 2026. This document extracts the mathematical objects, informative interventions, and core results—not experimental recipes. **Measured results**, **mathematical consequences**, and **unproved hypotheses** are distinguished throughout. Links identify the source of each group of measurements.

The strongest current interpretation is that **a small change to the conditioning interface steers a frozen drafter toward useful target-token decisions. Much of that change behaves like a domain-dependent constant before normalization, but the smaller variable component can matter disproportionately for uninterrupted agreement.** Neither “undoing target LoRA” nor “rank two is universally sufficient” explains all the evidence. The pooled AUF results especially require a broader account.

## Measurement coverage: what was actually timed

**Energy retention and CE retention are not deployment metrics.** Live average acceptance length $\tau$ includes the verifier/bonus token; fixed-prefix draft length excludes it. Neither should be substituted for the other. A missing live metric means **not reported for that intervention**, not zero and not unchanged.

| Analysis | Live timing / average live acceptance available? | Where the explicit numbers appear |
|---|---|---|
| Rank truncation and rank controls | Yes | Relevant source reports linked in each section |
| Original Math constant / centered / full correction | Yes | Section 3 |
| Four-domain geometric interventions, including parallel/perpendicular and constant | No live intervention timings; prediction probes only | Sections 3–4 and linked source report |
| Later Math/KiCad mean, fitted bias and fusion | Yes | Section 7 |
| RMSNorm radial/tangent, readers and bias perturbations | Fixed-prefix draft lengths only | Section 6 and linked causality report |
| Coding and NanoCoder diagnosis, scaling and objectives | Live controls plus separate fixed-prefix probes | Relevant source reports linked in each section |
| Latest individual/pooled AUF geometric interventions | Fixed-prefix lengths only; pooled serving is a separate experiment | Section 10 |

The extended metric appendix has been removed as requested. The tables retained in Sections 1–10 keep source cohorts and comparator definitions separate; linked reports contain the extended results.

## 1. The object being studied

At one context position, concatenate five target hidden states into $h\in\mathbb R^{12800}$. The native fusion matrix is $F_0\in\mathbb R^{2560\times12800}$. Define

$$
u=F_0h,\qquad W=BA,\qquad c(h)=Wh,\qquad z=N(u+c(h)).
$$

Here $u$ is the original fused context, $W$ is the learned matrix update, $c(h)$ is its correction **at this particular input**, and $N$ is the existing RMSNorm. The frozen drafter consumes the sequence of normalized contexts $z$ and predicts future tokens. Its weights being frozen does not make its predictions fixed: changing its inputs changes its activations and logits.

A low-rank update has $\operatorname{rank}(W)\le r$. This constrains the correction, **not the rank of the full matrix $F_0+W$**. The factors themselves are not uniquely identified:

$$
BA=(BR^{-1})(RA)
$$

for any invertible $R$. Therefore spectra and directions of the **product $W$**, or orthonormal input/output subspaces, are meaningful objects; individual factor coordinates do not have an invariant interpretation.

Four different quantities must remain separate:

| Quantity | What it answers |
|---|---|
| Singular-value energy of $W$ | Is the matrix update compressible? |
| Distribution of $Wh$ on actual inputs | Is the correction nearly constant or strongly input-dependent? |
| Token loss and decision margins | Does the correction improve the drafter's predictions? |
| Accepted-prefix length and live speed | Do useful predictions form uninterrupted runs, and do they save time? |

Sources: [rank study](experiment_logs/2026-09-07_dflash_lora_rank.md), [four-domain interpretability](experiment_logs/2026-09-09_dflash_fusion_interpretability.md).

## 2. Low rank is real, but weight energy is not functional importance

For $W=U\Sigma V^\top$, retain $W_k=U_k\Sigma_kV_k^\top$. The fraction of squared matrix energy retained is

$$
E_k=\frac{\sum_{j\le k}\sigma_j^2}{\sum_j\sigma_j^2}.
$$

The informative interventions are using $W_k$ alone and using the complement $W-W_k$. Merely observing a steep spectrum cannot show which part causes a prediction benefit.

**Measured on the earlier Math CE mapper:**

- The top two directions retain **99.926% of matrix energy** and **99.43% of the source mapper's latency reduction**. Full and compressed updates give **1.2019× / 1.2005×** native-drafter speed on the same heldout cohort.
- Removing those directions gives **0.9980×** native speed: essentially no remaining benefit.
- Across three seeds, rank-two input/output principal-angle cosines span **0.965–0.988**. These are closely aligned subspaces on this workload, not proof of a unique optimum.
- Direct rank-two fitting gives only about **1.136×**, below fitting rank 56 and then compressing. Existence of a compact solution does not establish that the same solution is easily reached in a compact parameterization.
- Compressing a folded full mapper to rank 56 retains **88.706%** of weight energy but gives only **1.0653×** speed. Compressing direct-full fusion retains only **63.234%** yet gives **1.2534×**. These are different source solutions, but decisively undermine ranking compression quality by retained weight energy alone.

**Why keeping most of the matrix energy does not guarantee keeping its behavior.** The original mapper outputs $Wh$ for a hidden vector $h$. After compression, it outputs $W_kh$. Their difference is

$$
e(h)=Wh-W_kh=(W-W_k)h.
$$

The quantity that matters here is how much this **output changes on the hidden vectors the model actually produces**. Looking only at the removed matrix entries does not tell us that.

For a made-up two-coordinate example, suppose compression removes the row $[0.01,0]$. That looks small. But on input $h=[1000,0]^\top$, the output changes by $10$. Conversely, removing the larger row $[0,1]$ changes the output by zero on that same input. The input determines which removed weights matter. These numbers illustrate the algebra; they are not measurements from our models.

To measure this across many actual hidden vectors, average the squared output change. Let $S=\mathbb E[hh^\top]$: its entries record the average products of input coordinates, including their magnitudes and how they vary together. Then

$$
\mathbb E\|(W-W_k)h\|^2
=\operatorname{tr}\big((W-W_k)S(W-W_k)^\top\big).
$$

The left side means **average squared change in the mapper's output**. On the right, $\operatorname{tr}$ means summing diagonal entries; this is simply another way to calculate exactly the same number using $S$. In contrast, squared Frobenius error $\|W-W_k\|_F^2$ just sums the squared removed matrix entries, without considering the inputs. The two errors coincide when $S=I$, but actual hidden vectors need not satisfy that condition.

There is a second step: **a small change in the mapper's output can still change the predicted token.** Suppose the correct token has logit $5.00$ and a competing token has $4.99$. If compression changes the downstream logits to $4.98$ and $4.99$, the prediction flips despite the small numerical change. If this is an early draft token, the accepted prefix ends there. A similar change would not flip a prediction whose winning token had a large lead.

So there are three separate questions: how much of the matrix did we remove; how much does that change its outputs on real inputs; and does that change which tokens win? Ordinary SVD optimizes the first. Compression designed around actual hidden vectors would address the second; compression designed around prediction changes would address the third. **Those latter approaches are possible research directions, not methods already validated by our experiments.**

Sources: [rank/compression](experiment_logs/2026-09-07_dflash_lora_rank.md), [direct-rank controls](experiment_logs/2026-09-08_dflash_lora_decisive_controls.md).

## 3. A linear map can produce an almost constant correction

This section asks: **does the mapper produce a different correction for every token position, or mostly the same correction over and over?** We are measuring its output vectors $c(h)=Wh$, not the entries of the matrix $W$.

**First, separate the shared correction from the part that varies.** Collect corrections $c_1,\ldots,c_n$ at $n$ response-token positions. Their average is a vector:

$$
\mu=\frac{1}{n}\sum_{i=1}^n c_i.
$$

Here $i$ identifies a sampled token position. Define its remainder as $\delta_i=c_i-\mu$. Then, exactly,

$$
c_i=\mu+\delta_i.
$$

The same $\mu$ appears at every position; $\delta_i$ describes how that position differs from the average. The remainders average to zero by construction.

**Second, measure how much of the correction's magnitude comes from each part.** “Energy” means squared vector length: $\|c_i\|^2$ is the sum of the squared coordinates of $c_i$. Expanding gives

$$
\|c_i\|^2=\|\mu\|^2+2\mu^\top\delta_i+\|\delta_i\|^2.
$$

When we average across positions, the middle term disappears because the remainders average to zero:

$$
\underbrace{\frac{1}{n}\sum_i\|c_i\|^2}_{\text{total average correction energy}}
=
\underbrace{\|\mu\|^2}_{\text{shared component}}
+
\underbrace{\frac{1}{n}\sum_i\|\delta_i\|^2}_{\text{varying component}}.
$$

The reported mean-energy fraction is therefore

$$
\text{mean-energy fraction}
=\frac{\|\mu\|^2}{\frac{1}{n}\sum_i\|c_i\|^2}.
$$

For Math, **92.60%** of the measured response correction energy belongs to the shared component and **7.40%** to the varying remainder. This does **not** mean 92.60% of token corrections are identical, nor that the remainder is unimportant for predictions.

For an illustrative example—not model measurements—consider

$$
c_1=(10,1),\qquad c_2=(10,-1),\qquad c_3=(10,0).
$$

Their mean is $\mu=(10,0)$, and the mean-energy fraction is $100/((101+101+100)/3)\approx99.34\%$. The corrections differ, but their shared offset dominates their squared magnitude.

**Third, test whether the shared vector actually helps predictions.** A separate intervention replaces the input-dependent correction $Wh$ with one fixed vector $\mu_{\mathrm{train}}$, estimated from training features. Evaluation then uses that same vector at each context position instead of recomputing $Wh$. Its usefulness is measured by

$$
\text{CE benefit retained}
=\frac{L_{\mathrm{native}}-L_{\mathrm{constant}}}
{L_{\mathrm{native}}-L_{\mathrm{full}}}.
$$

Here the three losses are CE with no correction, with the constant correction, and with the full learned correction. Math's constant retains **90.1% of the full correction's CE reduction**. This is a functional intervention, whereas 92.60% is a description of vector magnitudes. Neither percentage measures speedup.

The following measurements concern the earlier uniform-CE mappers:

| Domain | Top-two weight energy | Response correction energy in its mean | CE benefit retained by an independently calibrated training mean |
|---|---:|---:|---:|
| Math | 99.93% | 92.60% | 90.1% |
| KiCad | 98.46% | 90.34% | 86.8% |
| Rust | 99.99% | 92.03% | 93.4% |
| CS | 99.99% | 86.95% | 76.9% |

The table deliberately separates three quantities: compressibility of the **weights**, constancy of their **outputs**, and usefulness for **prediction loss**. The descriptive energy calculation uses the mean of evaluated response corrections; the constant intervention uses an independently estimated training mean. Those means need not be identical.

**Why can a linear map behave like a constant without a bias parameter?** Let $m_h=\mathbb E[h]$ be the average hidden vector. Linearity gives

$$
Wh=\underbrace{Wm_h}_{\text{constant}}
+\underbrace{W(h-m_h)}_{\text{input-dependent remainder}}.
$$

The first term can dominate on the inputs we encounter, even though the mapping is not constant on arbitrary inputs. In distribution notation, the same energy decomposition is

$$
\mathbb E\|Wh\|^2
=\|Wm_h\|^2+\operatorname{tr}\big(W\operatorname{Cov}(h)W^\top\big).
$$

The covariance describes variation around the mean hidden vector. The trace term is simply the average squared size of the varying output $W(h-m_h)$. This is the population version of the finite-sample identity above.

**Important qualification:** the first Math study found **44.56% mean energy across prompt plus response positions**, but **92.51% on response positions**. “Nearly constant” is distribution- and segment-dependent, not an unconditional property of the adapter.

The full correction has lower CE than the constant in all four domains. The centered correction $c-\mu$ also helps, especially on KiCad. Mean and centered CE reductions are not additive because normalization and the downstream model are nonlinear.

**Live deployment check for the original Math constant intervention.** These are actual timed evaluations, not speed estimates from CE or energy. Here $\tau$ is average emitted tokens per verification step, including the verifier/bonus token. The constant's speedup is **1.1282×** in the source (correcting the earlier chat value of 1.1280×).

| Correction | Seconds | Tok/s | Tau | Accepted/proposed | vs original (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 155.899 | 122.32 | 4.4771 | 14854/64080 | 1.0000× [1.0000, 1.0000] |
| constant | 138.189 | 138.00 | 5.0816 | 15355/56430 | 1.1282× [1.1054, 1.1516] |
| centered | 139.164 | 137.03 | 5.0438 | 15326/56850 | 1.1203× [1.1031, 1.1387] |
| full | 128.352 | 148.58 | 5.4650 | 15583/52350 | 1.2146× [1.1880, 1.2428] |

| Derived comparison in this study | Value |
|---|---:|
| Constant: fraction of full correction's latency reduction retained (reported) | 64.3% |

This live study is separate from the four-domain CE table above. That table's constant interventions have no corresponding live timing in the four-domain report. Additional survival measurements remain in the linked source report.

Sources: [original constant intervention](experiment_logs/2026-09-08_dflash_fusion_mechanism.md), [four-domain analysis](experiment_logs/2026-09-09_dflash_fusion_interpretability.md).

## 4. Why the useful correction is not simply undoing target adaptation

Evaluate base and adapted target features on the **same token prefix**. Let

$$
u=F_0h^{L},\qquad u_0=F_0h^0,\qquad t=u-u_0.
$$

Here $t$ is the target-induced feature shift. Literal feature restoration would use $c=-t$. Decompose the actual learned correction as

$$
c_{\parallel t}=\frac{c^\top t}{\|t\|^2}t,\qquad
c_{\perp t}=c-c_{\parallel t}.
$$

**These vectors are defined separately at each token position.** Position $i$ has its own $c_i$ and $t_i$; we project $c_i$ onto its own $t_i$, not onto an average shift. The table's geometry summarizes **heldout response positions**, with prompt positions measured separately:

- Parallel-energy percentage is $100\sum_i\|c_{\parallel,i}\|^2/\sum_i\|c_i\|^2$. It is a ratio of summed energies, not an unweighted average of per-token percentages.
- Mean cosine is the arithmetic average of per-position cosines across those response positions. Longer responses therefore contribute more positions.
- CE is a separate prediction measurement: average negative log-probability over valid response labels in the fixed sampled draft blocks. It is not an average over every prompt and response token. The intervention acts on the visible context vectors, including prompt context, before those predictions are scored.

For nonzero $t$, projection onto $-t$ gives exactly the same parallel vector: the two sign changes cancel. Replacing $t$ by $-t$ changes signed cosine, not the projection or its energy. At $t=0$ there is no shift direction to project onto.

| Domain | Correction energy parallel to $t$ | Full correction CE | CE after removing that parallel component | CE from exactly undoing $t$ | Native CE |
|---|---:|---:|---:|---:|---:|
| Math | 0.23% | 1.8724 | 1.8692 | 3.0829 | 3.0737 |
| KiCad | 0.49% | 1.3407 | 1.3717 | 1.7293 | 2.1279 |
| Rust | 4.18% | 4.4351 | 4.4595 | 5.2078 | 4.8790 |
| CS | 0.65% | 1.6736 | 1.6791 | 4.0210 | 2.4411 |

Removing the target-aligned component retains **94.5–100.3%** of the CE benefit. Exactly undoing the shift is weaker than the learned correction on KiCad and harmful on the other three. Mean cosine between $c$ and $t$ is only weakly negative, ranging from **−0.0294 to −0.1899**.

Two independent controls support this interpretation: the Math mapper improves even the **base target** by about **1.193×**, and fitting from base-target rather than adapted-target trajectories/features performs similarly on the adapted target. The latter changes both labels and features, so it does not isolate either factor.

These observations reject a simple restoration-only explanation. They do not prove that target adaptation has no influence. CS additionally combines fine-tuning and quantization, so its $t$ cannot be attributed solely to a LoRA.

Sources: [four-domain interventions](experiment_logs/2026-09-09_dflash_fusion_interpretability.md), [matched target controls](experiment_logs/2026-09-08_dflash_lora_decisive_controls.md).

## 5. RMSNorm makes a constant offset context-dependent downstream

**This section returns to the constant correction in Section 3.** Section 4 asked whether the full correction undoes the target-induced shift $t$. Here the question is different: **how can a constant correction still have different effects at different positions after RMSNorm?** The reference direction here is the original fused context $u$, not $t$.

**Start with the inputs.** At a particular position, $u$ is the original fusion output and $b$ is a constant correction shared across positions. The drafter receives $N(u+b)$ instead of $N(u)$.

**What normalization does.** RMSNorm calculates a typical coordinate size and divides by it:

$$
r(u)=\sqrt{\frac{u_1^2+\cdots+u_d^2}{d}+\epsilon},
\qquad N(u)=g\odot\frac{u}{r(u)}.
$$

Here $d$ is the number of coordinates, $\epsilon$ prevents division by zero, and $g$ is the frozen coordinate-wise gain. The symbol $\odot$ means multiplying corresponding coordinates. To understand the following examples, ignore epsilon and gain temporarily. Normalization then removes overall scale while preserving direction.

**Stretching a vector can disappear.** Suppose $u=(3,4)$ and $b=(3,4)$. Adding them gives $(6,8)=2u$. The denominator doubles too, so $N(2u)=N(u)$ when epsilon is zero. A correction along $u$ is called **radial**: it moves outward along the same arrow.

**Moving sideways survives.** Instead take $b=(-0.4,0.3)$. It is perpendicular to $u=(3,4)$ because $3(-0.4)+4(0.3)=0$. Adding it gives $(2.6,4.3)$, a different direction. Dividing by a scalar does not restore the original direction. This sideways component is called **tangent**. Any correction can be decomposed into a part along $u$ and a part perpendicular to $u$.

**The same constant can affect positions differently.** Take $b=(1,0)$ everywhere:

| Original vector | After adding the same $b$ | Effect before the frozen gain, ignoring epsilon |
|---|---|---|
| $(3,0)$ | $(4,0)$ | Same direction; normalization removes the change |
| $(0,3)$ | $(1,3)$ | Direction changes; the change survives normalization |

These are illustrative vectors, not measured activations. They show why $N(u+b)-N(u)$ depends on $u$ even when $b$ is constant.

**What the experiment found.** For the tested Math/KiCad biases, only **0.17% / 0.23%** of bias energy was radial. Radial-only CE was effectively unchanged; tangent-only CE tracked the full bias. Thus the bias mainly changes direction rather than just stretching the context vector. These are bias interventions from the steering-causality study, distinct from Section 4's full-correction projections onto target shift $t$.

**The precise small-change formula.** The Jacobian describes the local effect of adding $b$:

$$
N(u+b)-N(u)\approx J_N(u)b,
\qquad
J_N(u)b=\frac{g}{r}\odot\left(b-\frac{u(u^\top b)}{d r^2}\right),
\qquad r=r(u).
$$

Read this as “subtract most of the along-$u$ component, scale what remains, and apply the gain.” The Jacobian expression is exact; using it to approximate the finite change is not. In particular:

- For perpendicular $b$, $u^\top b=0$, giving $g\odot b/r$.
- For radial $b=\alpha u$, it gives $g\odot b\,\epsilon/r^3$, strongly suppressed when epsilon is negligible relative to activation scale.

The measured median relative errors of this approximation were **1.38% / 1.73%** for Math/KiCad. Those percentages describe approximation error in the normalized vector change—not CE or speed improvement. No radial sign crossings occurred. Positive rescaling is approximately canceled, but a negative rescaling reverses direction; large changes cannot automatically be explained by this local approximation.

**Connection to Section 3:** an almost constant correction before normalization need not produce a constant change afterward, nor identical changes in predictions. However, the radial component was already tiny, and no experiment removing normalization was tested. This evidence does not establish that RMSNorm itself causes the adaptation benefit.

Source: [steering causality](experiment_logs/2026-09-09_dflash_steering_causality.md).

## 6. The nearly constant feature reader—and its crucial random control

**The question comes from Section 3:** the full mapper often outputs nearly the same correction vector. Could it be doing something as simple as “read a number close to one from the hidden state, then multiply a useful constant vector by that number”?

This is a diagnostic replacement of the learned mapper, not a claim that we have already identified its exact internal computation.

**Start with the simplest possible version.** Let $\mu$ be the useful average correction obtained from the trained mapper. Construct a scalar—a single number—from each hidden vector:

$$
s(h)=v^\top h.
$$

Here $v$ is a vector of weights. The dot product multiplies corresponding coordinates and adds the products. We call this a **reader** because it reads one number from the hidden state. Its correction is

$$
c_{\mathrm{reader}}(h)=\mu\,s(h).
$$

For an illustrative $\mu=(10,2)$:

| Number read from the input | Correction produced |
|---:|---|
| 0.98 | $(9.8,1.96)$ |
| 1.00 | $(10,2)$ |
| 1.02 | $(10.2,2.04)$ |

If the number stays close to one, the correction stays close to $\mu$. The input changes its strength, but the output always lies along the same vector. Algebraically, the replacement matrix is $\mu v^\top$, which has rank at most one. Setting the number to exactly one instead gives the fixed-mean intervention from Section 3.

**Where may the reader look?** The learned update $W$ only responds to certain input directions: its row space. An input component orthogonal to this space is ignored by $W$. We first restrict the reader to this learned input space, asking whether it contains a combination that stays almost constant on actual data.

Let the columns of $Q$ be perpendicular unit vectors spanning that space. Then

$$
z=Q^\top h,\qquad s(h)=q^\top z=q^\top Q^\top h.
$$

$z$ contains the hidden vector's coordinates along those directions; $q$ tells us how to combine those coordinates into one number. This is the previous reader with $v=Qq$. “Learned reader” below means a reader calibrated within the **learned mapper's input space**, not the original mapper itself.

**How do we make its number nearly constant?** We use training features to choose $q$ with two goals:

1. Its average output should be one, so it preserves the scale of $\mu$.
2. Its output should vary as little as possible across inputs.

Write $m=\mathbb E[z]$ for the mean coordinates and $C=\operatorname{Cov}(z)$ for their variation around that mean. The mean and variance of our scalar are

$$
\mathbb E[s]=q^\top m,\qquad
\operatorname{Var}(s)=q^\top Cq.
$$

Therefore the calibration problem is

$$
\min_q\;\underbrace{q^\top Cq}_{\text{variation of the scalar}}
+\underbrace{\lambda\|q\|^2}_{\text{penalty on large reader weights}}
\quad\text{subject to}\quad
\underbrace{q^\top m=1}_{\text{average scalar equals one}}.
$$

The positive penalty $\lambda$ discourages unstable large weights. Without the mean constraint, choosing $q=0$ would trivially give zero variance but no useful correction. No token CE is optimized in this reader calibration: it is a test of the feature geometry using the already learned output vector $\mu$.

For nonzero $m$ and positive $\lambda$, this has the closed-form solution

$$
q=\frac{(C+\lambda I)^{-1}m}
{m^\top(C+\lambda I)^{-1}m}.
$$

$I$ is the identity matrix. The numerator weights the mean direction according to how variable the features are; the denominator rescales the result so $q^\top m=1$. The resulting correction is exactly

$$
c_{\mathrm{reader}}(h)=\mu\,q^\top Q^\top h.
$$

The mean-one constraint holds on the calibration data. On heldout data, the mean can differ from one.

**The crucial control: choose the input space randomly.** Repeat the same calibration in an independent random input space of the same dimension. Keep the **same useful output vector $\mu$**. This asks whether the learned input space is special, or whether nearly constant scalars are also easy to read from other directions in these features.

This is not an untrained random adapter: its input reader is still calibrated on training features, and its output direction still comes from the trained mapper.

| Domain | Heldout mean scalar, learned-space reader | Learned-space CV | Random-space CV | CE benefit retained: learned-space / random-space / fixed mean |
|---|---:|---:|---:|---|
| Math | 0.9730 | 0.1313 | 0.1912 | 91.0% / 89.6% / 90.2% |
| KiCad | 1.0142 | 0.1008 | 0.2042 | 88.3% / 85.8% / 86.9% |

CV means standard deviation divided by absolute mean. Thus Math's learned-space CV of 0.1313 means its scalar's standard deviation is about **13.13% of its mean**. It does not mean every value is within 13.13% of one. Smaller CV means less relative variation. The random-space reader varies more, but retains nearly as much CE benefit.

**What happened to prediction lengths?** These are fixed-prefix probe results, **not live speculative-decoding measurements**. The length counts consecutive correct draft proposals and excludes the verifier token. Live speedup, live latency reduction and live average acceptance were **not measured for the reader interventions**.

| Domain | Intervention | CE | Average fixed-prefix draft length | Live speedup |
|---|---|---:|---:|---|
| Math | Native | 3.0737 | 4.6875 | Not measured in this probe |
| Math | Full fusion correction | 1.8730 | 5.3125 | Not measured in this probe |
| Math | Fixed mean | 1.9904 | 5.1641 | Not measured in this probe |
| Math | Learned-space reader | 1.9814 | 5.1719 | Not measured |
| Math | Random-space reader | 1.9975 | 5.1484 | Not measured |
| KiCad | Native | 2.1279 | 6.3633 | Not measured in this probe |
| KiCad | Full fusion correction | 1.3409 | 8.3359 | Not measured in this probe |
| KiCad | Fixed mean | 1.4441 | 7.8906 | Not measured in this probe |
| KiCad | Learned-space reader | 1.4326 | 7.8398 | Not measured |
| KiCad | Random-space reader | 1.4527 | 7.8438 | Not measured |

Parent-study live results for full fusion and fixed mean remain in Section 7; they do not supply missing live reader measurements. The linked source report also contains the SVD1 and reader-residual controls.

**What we can conclude.** The learned input space supplies a steadier scalar than the tested random space, but much of this ability survives the random-space substitution. The useful output vector $\mu$ is held fixed, so the control separates finding a nearly constant input signal from finding a useful output direction. It supports the possibility that feature geometry makes approximate constant steering easy; it does not prove that the original mapper implements exactly this reader or that arbitrary random adapters work. Every tested rank-one reader has worse CE than full fusion, with paired intervals excluding zero CE excess. The varying structure in the full correction still provides additional benefit.

Source: [steering causality](experiment_logs/2026-09-09_dflash_steering_causality.md).

## 7. Useful constants, directly fitted biases, and non-identifiable decompositions

Extracting the mean of a learned matrix and directly fitting a bias are not equivalent experiments. In the later Math/KiCad steering study, the extracted mean retains about **62% / 71% of incremental speed gain**, while a directly fitted bias retains about **28% / 36%**. Their cosines with the extracted mean are only **0.5781 / 0.4271**. A useful constant demonstrably exists; failure of a particular bias fit to match it is not proof of insufficient constant-vector capacity.

For a combined correction $c_c(h)+b_c$, deleting its explicit bias leaves essentially all its CE benefit. Its bias alone retains only **3.9% / 5.0%**. The interaction statistic is

$$
I=L(c_c+b_c)-L(b_c)-L(c_c)+L(0).
$$

Positive measured values **0.04618 / 0.03742** mean overlapping, rather than superadditive, loss reductions in this decomposition. This does not identify unique functional roles: a matrix acting on nonzero-mean features can absorb part of an explicit bias.

Doubling a separately fitted bias lowers CE on both domains, but does not reliably improve prefix agreement; on KiCad, fixed-prefix length changes **7.3477 → 7.3203** despite CE improving **1.6889 → 1.6219**. Reversing it is harmful. Signed permutations mostly remove its benefit; the other domain's norm-matched bias retains only **20.7% / 16.4%** of full-fusion CE benefit. Direction matters, not just update norm.

Retained percentages need explicit denominators. For speed ratio $s_v=T_0/T_v$:

$$
R_{\mathrm{CE}}=\frac{L_0-L_v}{L_0-L_{\mathrm{full}}},\quad
R_{\mathrm{latency}}=\frac{1-1/s_v}{1-1/s_{\mathrm{full}}},\quad
R_{\mathrm{speed\ gain}}=\frac{s_v-1}{s_{\mathrm{full}}-1}.
$$

These are different. The original Math constant intervention retains **64.3% of latency reduction**; that number must not be conflated with the later study's incremental-speed percentages or approximately 90% CE retention.

**Live deployment results for the later steering study.** These fits and timings are separate from Section 3's original Math intervention. “Training mean” is the extracted constant, “bias” is directly fitted, and “bias_fusion” fits both. $\tau$ includes the verifier/bonus token. Full confidence intervals, inherited AR comparisons and capped/natural-stop breakdowns remain in the linked source report.

| Domain / variant | tok/s | × native | τ | Acceptance % |
| --- | ---: | ---: | ---: | ---: |
| math/native | 122.49 | 1.0000 | 4.4771 | 23.18 |
| math/training_mean | 138.17 | 1.1281 | 5.0789 | 27.19 |
| math/bias | 129.70 | 1.0589 | 4.7534 | 25.02 |
| math/fusion_r56 | 147.84 | 1.2069 | 5.4482 | 29.65 |
| math/bias_fusion | 147.83 | 1.2069 | 5.4588 | 29.73 |
| kicad/native | 159.61 | 1.0000 | 5.9526 | 33.02 |
| kicad/training_mean | 189.62 | 1.1880 | 7.0554 | 40.37 |
| kicad/bias | 175.01 | 1.0965 | 6.5208 | 36.81 |
| kicad/fusion_r56 | 202.08 | 1.2661 | 7.5045 | 43.36 |
| kicad/bias_fusion | 202.15 | 1.2665 | 7.5129 | 43.42 |

| Domain | Extracted mean: incremental speed gain retained | Direct bias: incremental speed gain retained |
|---|---:|---:|
| Math | About 62% | About 28% |
| KiCad | About 71% | About 36% |

These are fractions of the improvement above 1×, not fractions of latency reduction. The radial/tangent and reader interventions in the follow-up causality report have fixed-prefix measurements, not live speed measurements.

Sources: [learned steering](experiment_logs/2026-09-09_dflash_steering.md), [causality](experiment_logs/2026-09-09_dflash_steering_causality.md), [original mean intervention](experiment_logs/2026-09-08_dflash_fusion_mechanism.md).

## 8. The functional bottleneck is a sequence of decision boundaries

For one fixed block, let $s_j(v)$ be the draft logit for token $v$, and $y_j$ the saved target token. Define the target margin

$$
M_j=s_j(y_j)-\max_{v\ne y_j}s_j(v).
$$

A positive margin means the target token is the unique argmax. Let $I_j$ indicate correct argmax under the actual tie rule. Consecutive accepted draft length is

$$
K=\sum_{k=1}^{15}\prod_{j=1}^{k}I_j,\qquad
\mathbb E[K]=\sum_{k=1}^{15}\Pr(K\ge k).
$$

No independence assumption is needed. With conditional survival $a_j=\Pr(I_j=1\mid I_1=\cdots=I_{j-1}=1)$, the same expression is $\sum_k\prod_{j\le k}a_j$, where the condition has nonzero probability. This explains why unconditional token accuracy alone is insufficient.

CE can decrease while every argmax remains unchanged. Correcting a late token cannot extend the block if an earlier error persists. An actual first-failure repair requires the former failed slot to become correct **and all earlier slots to remain correct**.

**Measured consequences:**

- Rust: CE falls **4.8790 → 4.4345**, but only **20 net positions** become correct (131 repairs versus 111 regressions). Still-wrong predictions account for the net CE improvement, and full-block agreement falls **1.79% → 1.34%**. Doubling the update worsens prediction loss; “the correction is simply too weak” is unsupported.
- CS: native live acceptance is already **8.9293**, rising to **9.2884**. CE drops roughly **31.5%**, but top1 rises only **3.65 percentage points**. This is a different regime from Rust's low baseline acceptance.
- Initial NanoCoder: **916** token repairs versus **554** regressions; **99.0% of net summed CE reduction** is attributed to positions wrong in both conditions. This is not a statement that 99% of tokens are wrong. Examples include prose and whitespace failures, not only code semantics.
- Expanded NanoCoder: that still-wrong contribution falls to **82.9%**, and mean-correction energy falls **90.97% → 74.40%**. More input dependence accompanies more repairs, but this is association, not proof of causation.
- Dense versus sampled NanoCoder: lower CE and more fixed-prefix agreement yield only **1.0011×** live throughput, with interval **[0.9952, 1.0074]**. Additional token coverage does not automatically fix the decision bottleneck.

Live prefix visitation changes when acceptance changes. On KiCad, fixed-prefix first-token agreement improves **94.92% → 95.31%**, while live first-position survival falls **72.77% → 69.19%**. The policies visit different subsequent anchors. Interpret local prediction changes on matched prefixes, and use live measurements to establish deployment gains.

Sources: [coding diagnosis](experiment_logs/2026-09-09_dflash_coding_diagnosis.md), [NanoCoder diagnosis](experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md), [scaling](experiment_logs/2026-09-09_dflash_nanocoder_scaling.md), [dense comparison](experiment_logs/2026-09-09_dflash_nanocoder_dense.md).

## 9. AUF changes which decision boundaries receive supervision

Uniform CE supervises every eligible position. AUF retains the prefix through the first wrong argmax, **including that first failure**:

$$
L_{\mathrm{AUF}}=\frac{\sum_{b,j}m_{bj}w_{bj}[-\log q_{bj}(y_{bj})]}{\sum_{b,j}m_{bj}w_{bj}},\qquad
w_{bj}=\operatorname{stopgrad}\left(\prod_{i<j}I_{bi}\right).
$$

Here $b$ identifies a block, $j$ its predicted position, $q_{bj}(y_{bj})$ the probability assigned to the saved target token, and $m$ excludes invalid slots. Invalid slots contribute a factor of one to the prefix product, so padding does not break the prefix. Stop-gradient means the selected weights are treated as constants during differentiation. AUF uses the same token CE but concentrates its active terms on the currently usable prefix and its next obstacle. It is not direct differentiation of discrete accepted length, nor a theorem of optimal speed.

In the matched NanoCoder objective study:

| Objective | Ordinary probe CE | Fixed-prefix draft length | Live acceptance including verifier token | Live speed vs native |
|---|---:|---:|---:|---:|
| Uniform | 1.8514 | 5.5020 | 5.2810 | 1.0464× |
| Position decay | 1.8555 | 5.4893 | 5.2874 | 1.0469× |
| AUF | 2.1542 | 5.7578 | 5.4251 | 1.0718× |

AUF makes ordinary CE worse but improves useful prefixes and gives **1.0242×** uniform speed. In separate matched Math/KiCad comparisons it gives **1.0344× / 1.0444×** their uniform baselines. Domain effect sizes should not be compared as if all three experiments shared an identical data regime.

A further negative result matters: replacing masked-block prediction with clean causal next-token CE or final-hidden regression severely degrades NanoCoder deployment; the best new variant gives only **0.6690× native speed**. This does not prove causal CE intrinsically unsuitable. It demonstrates that a prediction objective cannot be interpreted independently of the inputs and attention structure under which it is learned and deployed.

Sources: [AUF objectives](experiment_logs/2026-09-09_dflash_nanocoder_objectives.md), [AUF domains](experiment_logs/2026-09-10_dflash_auf_domains.md), [causal-objective comparison](experiment_logs/2026-09-10_dflash_nanocoder_direct.md).

## 10. Latest AUF probes: individual and pooled mappers differ

**This study asks which parts of the AUF-trained correction are actually needed for longer correct draft prefixes.** It compares two kinds of mapper:

- **Individual:** a separate mapper for each domain. The Math row uses the Math mapper, KiCad uses the KiCad mapper, and NanoCoder uses the NanoCoder mapper.
- **Pooled:** one shared mapper trained on a mixture of the three domains. The same matrix is used for all three domain rows. The target still has the corresponding domain adapter active.

The checkpoints already existed. We change the correction they supply, without retraining, and compare predictions on identical saved prefixes: 32 heldout prefixes per domain, with up to eight draft blocks per prefix.

**What does a number such as 5.4297 mean?** Starting from each fixed anchor, count how many draft tokens are correct consecutively before the first mistake. Average that count across the sampled blocks. Thus 5.4297 means an average of about 5.43 consecutive correct proposals. It is **not a speed multiplier or a percentage**. The maximum is 15 on complete blocks; response ends can leave fewer valid slots. It excludes the verifier token and is not live average acceptance measured during generation.

**What each column changes.** The original fusion output $u$ always remains. Only the correction added before RMSNorm changes:

| Column | Correction added to $u$ | Plain-language meaning |
|---|---|---|
| Native | $0$ | Use the original drafter interface without adaptation |
| Full | $Wh$ | Use the entire learned update |
| Training mean | $\mu$ | Replace the update by its average output on training response features, calibrated for the evaluated domain |
| Centered | $Wh-\mu$ | Remove that average; keep only input-dependent deviations from it |
| Keep top 2 | $W_2h$ | Keep only the two largest singular components of the update matrix |
| Without top 2 | $(W-W_2)h$ | Delete those two components; keep the remaining update |

“Top 2” refers to each checkpoint's own matrix. For the pooled checkpoint these are its global top two directions, not a different decomposition optimized for each domain. Neither operation deletes the original fusion matrix. The mean and centered columns are complementary, as are the two SVD columns; their prediction benefits need not add because the drafter is nonlinear.

**Every numerical entry below is average fixed-prefix draft length; higher is better.** These interventions were not evaluated for live speed or latency reduction in this probe.

| Domain / mapper | Native | Full | Training mean | Centered | Keep top 2 | Without top 2 |
|---|---:|---:|---:|---:|---:|---:|
| Math / individual | 4.6875 | 5.4297 | 5.3203 | 4.9219 | 5.4648 | 4.6836 |
| Math / pooled | 4.6875 | 5.5156 | 5.2500 | 5.0352 | 5.2383 | 5.1172 |
| KiCad / individual | 6.3633 | 8.4688 | 8.0156 | 7.7422 | 8.1875 | 7.0430 |
| KiCad / pooled | 6.3633 | 8.4141 | 7.9727 | 7.6797 | 8.0508 | 7.2344 |
| NanoCoder / individual | 4.4297 | 5.1836 | 4.8711 | 4.9453 | 5.1992 | 4.5000 |
| NanoCoder / pooled | 4.4297 | 5.2383 | 4.8320 | 4.7227 | 4.7109 | 4.9336 |

**Read the comparisons within a domain:**

- **Math, individual:** full gives 5.4297 and keeping two directions gives 5.4648. Deleting those two drops to 4.6836, essentially native's 4.6875. On this sample, those two directions preserve the benefit; the remaining directions alone do not.
- **Math, pooled:** full gives 5.5156, but keeping two gives only 5.2383. The remaining directions alone still give 5.1172, above native. Useful correction is not confined to the top two components of the pooled matrix.
- **NanoCoder shows the same contrast more strongly:** the individual mapper's top two give 5.1992 versus full 5.1836. The pooled mapper's top two give only 4.7109 versus full 5.2383. Its remaining directions give 4.9336, so discarding them loses useful information.
- **KiCad:** keeping two directions loses some benefit for both checkpoints, and their complements still improve on native. Neither checkpoint is fully explained by only its top two directions on this metric.

Small increases after truncation on this fixed sample do not establish that truncation reliably improves the model. These are prediction probes, not live deployment tests.

**The constant does not explain everything either.** For individual NanoCoder, the centered correction gives longer prefixes than the mean alone, even though its CE is slightly worse:

| Individual NanoCoder intervention | CE (lower is better) | Average fixed-prefix draft length (higher is better) |
|---|---:|---:|
| Mean only | 2.3029 | 4.8711 |
| Centered only | 2.3054 | 4.9453 |

That is another instance of lower CE not necessarily producing longer correct prefixes.

**What are repair and regression?** Both compare the full mapper to native on the same block:

- **First-failure repair:** native first fails at some slot; the mapper fixes that slot while keeping every earlier slot correct. The fraction is calculated among blocks with a native failure.
- **Prefix regression:** the mapper makes at least one formerly accepted native-prefix token wrong. This measures damage to the old correct prefix, rather than whether the old failure was repaired.

| Domain | Mapper | First-failure repair fraction | Prefix regression fraction |
|---|---|---:|---:|
| Math | Individual | 0.3206 | 0.0938 |
| Math | Pooled | 0.3206 | 0.0898 |
| KiCad | Individual | 0.5306 | 0.0195 |
| KiCad | Pooled | 0.5306 | 0.0195 |
| NanoCoder | Individual | 0.3119 | 0.0742 |
| NanoCoder | Pooled | 0.2936 | 0.0625 |

For example, 0.3206 means about 32.06% of eligible native first failures were repaired. These fractions are not token acceptance rates or speedups. Their denominators/events differ, and they do not account for how many tokens an extension or regression changes, so subtracting them does not give average length improvement.

Reversing the corrections sharply reduces prefix length; random norm-preserving permutations mostly remove the gain or make things worse. Full pooled corrections nevertheless match individual ones closely on this sample. Independent live pooled-serving reports also show roughly **0.989–0.996×** separate-mapper throughput in explicit-ID traffic. Those are comparisons to inherited controls, not a statistical equivalence claim or live tests of the compressed interventions.

The measured conclusion is limited: full pooled and individual mappers give similar fixed-prefix lengths here, but deleting parts of them has different effects. In particular, keeping two singular directions preserves individual Math/NanoCoder performance much better than pooled performance. This does not identify what any direction means semantically.

Sources: [final AUF probes](experiment_logs/2026-09-11_dflash_auf_mapper_probes.md), [pooled explicit-ID deployment](experiment_logs/2026-09-11_dflash_pooled_mixture.md), [pooled routed deployment](experiment_logs/2026-09-11_dflash_pooled_target_router.md).
