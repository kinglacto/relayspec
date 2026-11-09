# Rebuttal: Reviewer UbxB

## Weakness 1

> First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

We thank the reviewer for the precise analysis. RelaySpec's goal is to adapt a frozen drafter quickly and with
little training data: each LoRA-target fit uses 4,096 prompts and 512 updates. We prove below that linear maps, in view of the empirical evidence of all $F_i$ being full rank, lose no
expressiveness: for every update of a fusion block there exists a linear map that produces the same merged projection.
Proposition A below shows why the two require different learning rates; and once each is tuned, they match in throughput speedup.
The gap in Table 21 therefore reflects the shared learning rate, which was the maps' optimum. 

What is specific to the maps is
that their learning rate does not depend on the scale of $F$. The tuned comparison further strengthens our claim that effective adaptation can be confined to a linear input interface or an equivalent paramterization.

**For every direct update there exists an equivalent linear map.** Let the merged block of stream $i$ be
$M_i = F_iW_i$ (maps) or $M_i = F_i + D_i$ (direct update). If $F_i$ is invertible, then

$$W_i \;\longmapsto\; D_i = F_i\,(W_i - I), \qquad D_i \;\longmapsto\; W_i = I + F_i^{-1}D_i$$

is a bijection, so both parameterizations represent exactly the same set of merged projections. All drafters we
examined were found to have full-rank fusion blocks: the Qwen3-4B, Qwen3-8B and Llama-3.1-8B DFlash drafters and the
Qwen3-4B EAGLE-3 drafter.

**Why the two parameterizations need different learning rates.**

**Setup.** The drafter reads the target only through the fused context
$$
c \;=\; \mathrm{RMSNorm}\!\Big(\sum_{i=1}^{5} M_i\, h_i\Big),
\qquad
\mathrm{RMSNorm}(z) \;=\; g \odot \frac{z}{\sqrt{\tfrac{1}{d}\lVert z\rVert^2 + \epsilon}} ,
$$
Let $L(M)$ denote the training loss as a function of $M = [M_1,\dots,M_5]$.

*Lemma (the loss ignores the scale of $M$).* For every $s > 0$ (neglecting the small constant $\epsilon$),
$$
\mathrm{RMSNorm}(s\,z) \;=\; g \odot \frac{s\,z}{\sqrt{\tfrac{s^2}{d}\lVert z\rVert^2}} \;=\; \mathrm{RMSNorm}(z)
\quad\Longrightarrow\quad
L(sM) \;=\; L(M).
$$
Differentiating both sides with respect to $M$ (applying chain rule):
$$
s\,\nabla L(sM) \;=\; \nabla L(M)
\quad\Longrightarrow\quad
\nabla L(sM) \;=\; \tfrac{1}{s}\,\nabla L(M).
$$

*Proposition A* (idealized: $\epsilon = 0$ in RMSNorm and Adam, no weight decay, no gradient clipping). Rescale the frozen fusion blocks, $F \mapsto sF$ with $s > 0$. According to the lemma, this leaves the drafter
unchanged. Then:
1. **Maps.** The training problem in $W$ is unchanged, with identical gradients. Every optimizer, at every learning rate,
   follows the same trajectory, so the optimal learning rate does not depend on $s$.
2. **Direct update.** Training $D_i$ at learning rate $\eta$ on the rescaled drafter is identical to training it at
   learning rate $\eta/s$ on the original drafter. Hence the optimal learning rate scales with $F$:
   $$\eta^{*}(s) \;=\; s\,\eta^{*}(1).$$

*Proof of 1.* The map loss on the fusion block is
$$
\ell_s(W) \;=\; L(sF\,W) \;=\; L(F\,W) \;=\; \ell_1(W).
$$
Its gradient is also unchanged:
$$
\nabla_W \ell_s(W) \;=\; (sF)^{\top}\,\nabla L(sF\,W) \;=\; (sF)^{\top}\,\tfrac{1}{s}\,\nabla L(F\,W) \;=\; F^{\top}\,\nabla L(F\,W) \;=\; \nabla_W \ell_1(W).
$$
With identical losses and gradients from the same initialization $W_0 = I$, training is identical for every learning
rate.

*Proof of 2.* Let $\tilde D = D/s$. The direct-update loss on the rescaled drafter is
$$
\ell_s(D) \;=\; L(sF + D) \;=\; L\big(s\,(F + D/s)\big) \;=\; L(F + \tilde D) \;=\; \ell_1(\tilde D),
$$
so, by chain rule ($\tilde D = D/s$),
$$
\nabla_D\, \ell_s(D) \;=\; \nabla_D\, \ell_1(D/s) \;=\; \tfrac{1}{s}\,\nabla \ell_1(\tilde D).
$$
Adam updates a parameter by
$$
D \;\leftarrow\; D - \eta\, \frac{\hat m}{\sqrt{\hat v} + \epsilon},
\qquad
\hat m = \frac{1-\beta_1}{1-\beta_1^{t}}\sum_{k=1}^{t}\beta_1^{\,t-k}\,g_k,
\qquad
\hat v = \frac{1-\beta_2}{1-\beta_2^{t}}\sum_{k=1}^{t}\beta_2^{\,t-k}\,g_k^{2}.
$$
Every gradient is $g_k = \tfrac{1}{s}\,\tilde g_k$, where $\tilde g_k$ is the gradient of the original problem. Hence
$$
\hat m = \tfrac{1}{s}\,\hat{\tilde m},
\qquad
\sqrt{\hat v} = \tfrac{1}{s}\,\sqrt{\hat{\tilde v}}
\qquad\Longrightarrow\qquad
\frac{\hat m}{\sqrt{\hat v} + \epsilon}
\;=\; \frac{\hat{\tilde m}}{\sqrt{\hat{\tilde v}} + s\,\epsilon}
\;\approx\; \frac{\hat{\tilde m}}{\sqrt{\hat{\tilde v}} + \epsilon}
\;=:\; u ,
$$
is the step Adam computes on the original problem ($\epsilon = 10^{-8} \ll \sqrt{\hat{\tilde v}}$). Dividing the update of
$D$ by $s$:
$$
D \;\leftarrow\; D - \eta\, u
\quad\Longleftrightarrow\quad
\tfrac{D}{s} \;\leftarrow\; \tfrac{D}{s} - \tfrac{\eta}{s}\, u
\quad\Longleftrightarrow\quad
\tilde D \;\leftarrow\; \tilde D - \tfrac{\eta}{s}\, u .
$$
This is Adam on the original problem at learning rate $\eta/s$, from the same initialization $\tilde D^{(0)} = 0$. Hence
the best learning rate on $sF$ is $s$ times the best learning rate on $F$:
$$
\eta^*(s) \;=\; s\,\eta^*(1).
$$
Our recipe uses weight decay $0$ but a small nonzero $\epsilon$ and gradient
clipping 1, so there they hold approximately; the direct test below measures how closely. $\blacksquare$

Thus, the larger the frozen fusion weights $F$, the larger the learning rate the direct update needs. The maps' best learning rate, however, does not depend on the size of $F$. No one rescales $F$ deliberately, but trained fusion blocks
differ in scale. We measure a block's scale by its gain $\lVert F_i\rVert_F/\sqrt{d}$: the factor by which $F_i$ stretches
a typical input vector, which equals $s$ for $F_i = sI$. The five blocks of the Qwen3-4B DFlash drafter have gains well
above 1, in line with the direct update's optimum lying at a larger learning rate below:

| Block | $F_1$ | $F_2$ | $F_3$ | $F_4$ | $F_5$ | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Gain $\lVert F_i\rVert_F/\sqrt{d}$ | 14.3 | 8.6 | 11.2 | 8.7 | 4.1 | 9.4 |

The sweep is log-spaced around the paper's learning rate for LoRA targets ($10^{-4}$). The table reports mean acceptance length on
the development split, as a geometric mean over the three targets, with only the learning rate varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

The maps reach their best at the paper's learning rate, while the direct update's optimum lies at a larger learning
rate. Proposition A explains why the two differ: the direct update's best learning rate grows with the size of $F$,
while the maps' does not depend on it. The proposition does not fix the size of the gap, which the table measures.

**Direct test of Proposition A.** We multiplied the frozen fusion of the Qwen3-4B DFlash drafter by $s = 8$ and
$s = 1/8$. This leaves the drafter's function unchanged but changes its weight scale. We then retrained both
parameterizations on the same data, each target at its own $s = 1$ development-selected learning rate (pre-registered four-point grid,
$3\times10^{-5}$ to $10^{-3}$). Development
acceptance length, geometric mean over the three targets:

| | $s = 1$ | $s = 8$ | $s = 1/8$ |
|---|---:|---:|---:|
| Maps, same learning rate | 7.19 | 7.16 | 7.14 |
| Direct update, same learning rate | 7.11 | 6.20 | 6.84 |
| Direct update, learning rate $\times s$ | 7.11 | 7.09 | 7.22 |

The maps need no retuning. At its previous learning rate the direct update loses acceptance length, and multiplying
the learning rate by $s$ recovers it, as part 2 predicts.

**Practical advantage: one learning rate across drafters.** Trained drafters differ in the scale of their fusion. We
repeated the learning-rate sweep on a second drafter, the Qwen3-4B EAGLE-3 drafter, on the same three LoRA targets with
the same grid, data size, schedule and development prompts. Its fusion blocks have much smaller gains:

| Drafter | Gains $\lVert F_i\rVert_F/\sqrt{d}$ of the fusion blocks | Mean |
|---|---|---:|
| DFlash | 14.3, 8.6, 11.2, 8.7, 4.1 | 9.4 |
| EAGLE-3 | 1.70, 1.72, 0.79 | 1.4 |

Development acceptance length of the EAGLE-3 drafter, geometric mean over the three targets (acceptance length is
compared only within a drafter, since EAGLE-3 and DFlash count it differently):

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 5.921 | **6.160** | 6.136 | 6.032 | 5.580 |
| Direct update $F_i + D_i$ | 5.935 | 6.208 | **6.265** | 6.140 | 5.652 |

Best learning rate per drafter: the best grid point, and the optimum of a parabola fitted in log learning rate through
the best grid point and its two neighbours:

| Drafter | Maps: best grid point | Maps: fitted optimum | Direct update: best grid point | Direct update: fitted optimum |
|---|---:|---:|---:|---:|
| DFlash | $10^{-4}$ | $1.45\times10^{-4}$ | $10^{-3}$ | $1.54\times10^{-3}$ |
| EAGLE-3 | $10^{-4}$ | $1.55\times10^{-4}$ | $3\times10^{-4}$ | $2.54\times10^{-4}$ |
| Ratio DFlash / EAGLE-3 | | 0.94 | | 6.1 |
| Ratio of mean gains | | | | 6.7 |

The maps' optimum stays at the same learning rate on both drafters, while the direct update's optimum moves down with
the smaller fusion, by close to the ratio of the gains. Proposition A covers an exact rescaling of one fusion, which we
test directly above. The two drafters' fusions also differ in direction, and the drafters themselves differ, so this
agreement supports the proposition's scaling rather than following from it. In practice, the maps can be
trained on a new drafter at the paper's learning rate, whereas the direct update needs a learning-rate sweep for each
drafter.

**Tuned comparison.** We re-ran the comparison with each parameterization's learning rate selected separately on
the development split (grid above). Each configuration was trained twice, on two independently drawn training sets of the same size, and we
report the mean on the original test prompts:

| Parameterization (32.8M parameters each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update $F_i + D_i$ | 1.326 | 2.341 | 1.113 | 1.443 |

Tuned separately, the two match (HM column). We will report this tuned comparison in place of the single-learning-rate ablation.

## Weakness 2

> Second, the strongest cross-model claims need more independent evaluation. Appendix A.2 explicitly states that the evaluation prompts in Tables 3–4 were used during method development. The fresh-prompt check is reassuring, but it covers only MATH and Chat for Qwen3-8B ← Qwen3-4B; it does not independently test code or the reverse/cross-family transfers. The limitation matters because transfer is sensitive to the fitting domain: for example, a NuminaMath fit achieves 0.777× native throughput on CodeAlpaca for that pair (Table 4), while cross-family transfer can fall substantially further below native. Thus, the near-native result is well supported for matched fitting conditions, but less so as a general claim about transfer.

We thank the reviewer for this suggestion. We now provide fully independent evaluation for code and for both additional
transfer directions.

**Five untouched cohorts.** We built five untouched 128-prompt cohorts: MATH, GSM8K, LiveCodeBench, CodeAlpaca and Chat. Throughput relative to the native drafter:

| Pair | Fit → fresh cohort | Fresh prompts | Original prompts (paper, Tables 3/4) |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | CodeAlpaca → CodeAlpaca | 0.963 | 0.936 |
| | CodeAlpaca → LiveCodeBench | 0.957 | 0.964 |
| Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | 0.971 | 0.946 |
| | NuminaMath → GSM8K | 0.708 | 0.710 |
| | CodeAlpaca → LiveCodeBench | 0.951 | 0.950 |
| | CodeAlpaca → CodeAlpaca | 0.800 | 0.761 |

The paper's checkpoints for Qwen3-4B ← Qwen3-8B were not preserved, so for this direction we retrained the fit with the
same recipe on the same 16,384 training prompts (target responses regenerated), fixed in advance, and evaluated it on
both prompt sets:

| Pair | Fit → fresh cohort | Fresh prompts | Original prompts (same retrained fit) | τ, original prompts (paper) | τ, original prompts (retrained fit) |
|---|---|---:|---:|---:|---:|
| Qwen3-4B ← Qwen3-8B | CodeAlpaca → CodeAlpaca | 0.929 | 0.946 | 4.92 | 4.92 |
| | CodeAlpaca → LiveCodeBench | 0.912 | 0.891 | 5.50 | 5.49 |

With the paper's checkpoints, all six cells on untouched prompts match the original prompts (within 0.01) or exceed them. The retrained reverse-direction fit stays within 0.02 or exceeds. Chat → Chat rows are omitted since no unused prompts remain in the Chat
fits' source (UltraFeedback ShareGPT) to construct an unseen new test set. 

**Dependence on the fitting domain.** A single fit on mixed math, code and chat data removes most of the dependence. All
three mixed fits (Table 5's and the two added for this rebuttal) use the same prompts selected by the Table 5 rule. A mixed fit has the same size and number of updates as a per-workload fit, with a third of
the data from each domain. This is the composition of the paper's Table 5 mixed fit, given explicitly:

| Fitting data | NuminaMath | CodeAlpaca | UltraFeedback chat | Trajectories | Updates |
|---|---:|---:|---:|---:|---:|
| Per-workload fit (Tables 3/4) | one domain only | | | 16,384 | 6,144 |
| One mixed fit (all three pairs) | 5,462 | 5,461 | 5,461 | 16,384 | 6,144 |

For Qwen3-4B ← Qwen3-8B: the mixed fit, evaluated on both prompt sets. Throughput relative to the native drafter:

| Qwen3-4B ← Qwen3-8B, one mixed fit | Fresh prompts | Original prompts (Tables 3/4) |
|---|---:|---:|
| MATH | 0.974 | 0.929 |
| GSM8K | 0.957 | 0.940 |
| LiveCodeBench | 0.876 | 0.868 |
| CodeAlpaca | 0.895 | 0.911 |
| Chat | 0.956 | 0.913 |

For the cross-family pair, we fitted one mixed model and evaluated it on the original Tables 3/4 prompts:

| Llama3.1-8B ← Qwen3-4B, original prompts | NuminaMath fit | Domain-matched fit | One mixed fit |
|---|---:|---:|---:|
| MATH | **0.946** | **0.946** (NuminaMath) | 0.919 |
| GSM8K | **0.710** | **0.710** (NuminaMath) | 0.709 |
| LiveCodeBench | 0.653 | 0.950 (CodeAlpaca) | **0.960** |
| CodeAlpaca | 0.512 | 0.761 (CodeAlpaca) | **0.767** |
| Chat (canonical evaluator, Table 4) | 0.527 | **0.670**(UltraFeedback) | 0.661 |
| Chat (matched harness, Table 3) | 0.521 | **0.665** (UltraFeedback) | 0.652 |

On all 480 Spec-Bench prompts (Table 5), throughput relative to the native drafter:

| Pair | Math fit | Chat fit | One mixed fit |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 0.946 | **0.998** | 0.994 |
| Llama3.1-8B ← Qwen3-4B | 0.621 | **0.712** | 0.705 |

 [TODO: add summary] One mixed fit therefore comes close to the domain-matched fit on every workload, without knowing the
workload in advance.

## Question 1

> In Table 21, how sensitive is the direct fusion-projection baseline to its learning rate or optimizer settings? Can you report a tuned comparison and, ideally, the ranks or conditioning of the frozen F_i blocks? This would clarify what advantage is specific to learning W_i.

**Sensitivity.** The direct update's optimum lies at a larger learning rate than the maps', in the direction Proposition A
(our reply to Weakness 1) explains. The table reports mean acceptance length on the development split, as a geometric mean over the
three LoRA targets, with only the learning rate varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

The maps reach their best at the paper's learning rate. The direct update needs a larger one.

**Tuned comparison.** Tuned separately and evaluated on the test prompts, the two match (table in our reply to
Weakness 1).

**Ranks and conditioning.** Every fusion matrix $F$ and every block $F_i$ is full rank (`torch.linalg.matrix_rank`,
FP64):

| Drafter | Rank of each block $F_i$ | Rank of $F$ | $\kappa(F_i)$ per block |
|---|---|---:|---|
| Qwen3-4B DFlash | 2560 (all 5) | 2560 | $1.2{\times}10^{6}$, $7.0{\times}10^{4}$, $9.5{\times}10^{4}$, $3.6{\times}10^{4}$, $8.0{\times}10^{4}$ |
| Qwen3-8B DFlash | 4096 (all 5) | 4096 | $1.6{\times}10^{6}$, $2.2{\times}10^{5}$, $3.6{\times}10^{5}$, $6.2{\times}10^{5}$, $3.9{\times}10^{5}$ |
| Llama-3.1-8B DFlash | 4096 (all 5) | 4096 | $4.2{\times}10^{5}$, $3.9{\times}10^{4}$, $8.7{\times}10^{5}$, $1.8{\times}10^{4}$, $1.3{\times}10^{5}$ |
| Qwen3-4B EAGLE-3 | 2560 (all 3) | 2560 | $3.2{\times}10^{4}$, $1.3{\times}10^{5}$, $3.7{\times}10^{4}$ |

Despite this conditioning, learning the maps by gradient descent through the frozen $F_i$ reaches the same throughput as
the tuned direct update.

**What is specific to learning $W_i$.** At equal width the function class is the same. Learning $W_i$ makes training
invariant to the scale of the frozen fusion (Proposition A): rescaling $F$ leaves the maps' best learning rate unchanged,
while the direct update's moves with it (direct test in our reply to Weakness 1).

## Question 2

> Can you provide a fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance? It would also help to specify which method-design choices were informed by the prompts used in Tables 3–4. These results would materially affect my confidence in the transfer claims.

Yes. The untouched code cohorts and the reverse and cross-family directions are given above. The design choices used these prompts as follows:

| Cross-model transfer: what was decided | On which prompts | Tables 3–4 prompts used? |
|---|---|---|
| The maps (one per stream, in front of the frozen fusion, Xavier initialization) | 128 held-out NuminaMath problems from an initial math-transfer experiment | No |
| Qwen3-8B ← Qwen3-4B only: training-set size and the loss for transfer chosen; 25% coverage, epochs and learning rate re-checked and kept | That pair's Tables 3–4 prompts (disclosed in Appendix A.2) | Yes, that pair only |
| Every other pair (reused recipe, no re-selection) and all evaluation cohorts added later | — | Indirectly: they reuse the recipe from row 2, with no selection on their own prompts |

We will add this list to Appendix A.2.
