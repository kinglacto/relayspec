# Response to Reviewer UbxB

*Reviewer scores: Rating 3 (weak acceptance), Soundness 2, Presentation 3, Informativeness 2, Confidence 3*

We thank the reviewer for the thorough review, the recognition of RelaySpec's practical adaptation interface, the breadth of its empirical study; and the precise suggestions that helped strengthen the paper.

## Weakness 1 & Question 1

> **Reviewer, Weakness 1:** First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

> **Reviewer, Question 1:** In Table 21, how sensitive is the direct fusion-projection baseline to its learning rate or optimizer settings? Can you report a tuned comparison and, ideally, the ranks or conditioning of the frozen F_i blocks? This would clarify what advantage is specific to learning W_i.


We thank the reviewer for this precise analysis of the two parameterizations; it prompted the tuned comparison and learning-rate theory below.

**Our core contribution** is that a linear transformation of the target's features is enough to reuse a frozen drafter. Because every fusion block we examined has full rank, the maps and a direct update of the fusion can represent exactly the same set of merged projections and they differ only in parameterization. The Table 21 gap came from a shared learning rate. When tuned separately, the two match in throughput.

**What learning $W_i$ adds** is robustness of the learning rate to the scale of the frozen fusion. We prove that the maps' best learning rate does not depend on that scale while the direct update's scales with it (Proposition A). Across three drafters, the maps' best learning rate stays at the paper's value, while the direct update's moves with the size of the fusion.

**For every direct update there exists an equivalent linear map.** Let the merged block of stream $i$ be
$M_i = F_iW_i$ (maps) or $M_i = F_i + D_i$ (direct update). If $F_i$ is invertible, then

$$W_i \;\longmapsto\; D_i = F_i\,(W_i - I), \qquad D_i \;\longmapsto\; W_i = I + F_i^{-1}D_i$$

is a bijection, so both parameterizations represent exactly the same set of merged projections. All drafters (Qwen3-4B, Qwen3-8B, Llama-3.1-8B DFlash drafters and
Qwen3-4B EAGLE-3 drafter) were found to have full rank fusion matrices $F_i$.

**Why the two parameterizations need different learning rates.**

**Setup.** The drafter reads the target only through $c = \mathrm{RMSNorm}\big(\sum_{i} M_i h_i\big)$, so the training loss
$L(M)$ with $M = [M_1,\dots,M_5]$, is scale invariant: $L(sM) = L(M)$, hence $\nabla L(sM) = \tfrac{1}{s}\nabla L(M)$ for every $s > 0$.

*Proposition A* (idealized: $\epsilon = 0$ in RMSNorm and Adam, no weight decay, no gradient clipping). Rescaling the frozen
fusion, $F \mapsto sF$, leaves the drafter unchanged, and:
1. **Maps:** training $W$ is unchanged, so the best learning rate does not depend on $s$.
2. **Direct update:** training $D$ at learning rate $\eta$ on $sF$ equals training it at $\eta/s$ on $F$, so $\eta^*(s) = s\,\eta^*(1)$.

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

*Proof of 2.* Assume the idealized setting of Proposition A ($\epsilon = 0$ in RMSNorm and Adam, no weight decay, no gradient
clipping). Compare two training runs of the direct update, both started from zero:
- **Run A:** fusion $F$, parameter $D'$, loss $\ell_1(D') = L(F + D')$, learning rate $\eta/s$.
- **Run B:** fusion $sF$, parameter $D$, loss $\ell_s(D) = L(sF + D)$, learning rate $\eta$.

We show that $D_t = s\,D'_t$ after every step $t$. Then $sF + D_t = s\,(F + D'_t)$, which by scale invariance of RMSNorm, is the same drafter
as Run A's.

*Losses and gradients.* By scale invariance of RMSNorm, $\ell_s(D) = L\big(s\,(F + D/s)\big) = L(F + D/s) = \ell_1(D/s)$, so by the chain rule
$$
\nabla \ell_s(D) \;=\; \tfrac{1}{s}\,\nabla \ell_1(D/s).
$$
Hence, as long as $D_k = s\,D'_k$, every gradient of Run B is $\tfrac{1}{s}$ times the corresponding gradient of Run A:
$g_k = \tfrac{1}{s}\,g'_k$.

*Adam's step.* Adam moves a parameter by $\eta\,u_t$, where
$$
u_t \;=\; \frac{\hat m_t}{\sqrt{\hat v_t}},
$$
with $\hat m_t$ a running average of the past gradients and $\hat v_t$ a running average of their squares. Scaling every
gradient by $\tfrac{1}{s}$ scales both $\hat m_t$ and $\sqrt{\hat v_t}$ by $\tfrac{1}{s}$, so $u_t$ is identical in the two runs.

*One step.* Therefore
$$
D_{t+1} \;=\; D_t - \eta\,u_t \;=\; s\,D'_t - \eta\,u_t \;=\; s\big(D'_t - \tfrac{\eta}{s}\,u_t\big) \;=\; s\,D'_{t+1}.
$$
Both runs start at zero, so $D_t = s\,D'_t$ at every step: training on $sF$ at learning rate $\eta$ gives the same drafter as
training on $F$ at $\eta/s$. Hence
$$
\eta^*(s) \;=\; s\,\eta^*(1).
$$
Our recipe uses weight decay $0$ but a small nonzero $\epsilon$ and gradient clipping, so both parts hold approximately and the rescaling test below confirms it.

Thus, scaling $F$ by $s$ scales the direct update's best learning rate by $s$ while the maps' best learning rate does not change. No one rescales $F$ deliberately, but trained fusion blocks
differ in scale. We measure a block's scale by its gain $\lVert F_i\rVert_F/\sqrt{d}$: the factor by which $F_i$ stretches
a typical input vector. The five blocks of the Qwen3-4B DFlash drafter have gains well
above 1, in line with the direct update's optimum LR lying above RelaySpec's:

| Block | $F_1$ | $F_2$ | $F_3$ | $F_4$ | $F_5$ | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Gain $\lVert F_i\rVert_F/\sqrt{d}$ | 14.3 | 8.6 | 11.2 | 8.7 | 4.1 | 9.4 |

The swept grid is log-spaced around the paper's learning rate for LoRA targets ($10^{-4}$). The table reports mean acceptance length on
the development split, as a geometric mean over the three targets, with only the learning rate varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

**Direct test of Proposition A.** We multiplied the frozen fusion of the Qwen3-4B DFlash drafter by $s = 8$ and
$s = 1/8$. This leaves the drafter's function unchanged but changes its weight scale. We then retrained both
parameterizations on the same data, each target at its own $s = 1$ development-selected learning rate. Development
acceptance length, geometric mean over the three targets:

| | $s = 1$ | $s = 8$ | $s = 1/8$ |
|---|---:|---:|---:|
| Maps, same learning rate | 7.19 | 7.16 | 7.14 |
| Direct update, same learning rate | 7.11 | 6.20 | 6.84 |
| Direct update, learning rate $\times s$ | 7.11 | 7.09 | 7.22 |

The maps need no retuning. At its previous learning rate the direct update loses acceptance length, and multiplying
the learning rate by $s$ recovers it, as predicted.

**A practical advantage of maps: one learning rate across drafters.** Proposition A covers rescaling one fusion; for drafters with multiple $F_i$ (which is true for DFlash and EAGLE-3), this result is empirical. We tested three drafters whose fusion blocks differ in scale: Qwen3-4B DFlash and Qwen3-4B EAGLE-3 on the three Qwen3-4B LoRA targets, and
Qwen3-8B DFlash on the paper's two Qwen3-8B LoRA targets (GSM8K, CodeAlpaca), all with the same grid, data size, schedule and
development protocol:

| Drafter | Gains $\lVert F_i\rVert_F/\sqrt{d}$ of the fusion blocks | Mean |
|---|---|---:|
| Qwen3-4B DFlash | 14.3, 8.6, 11.2, 8.7, 4.1 | 9.4 |
| Qwen3-8B DFlash | 16.6, 11.8, 13.7, 10.6, 5.3 | 11.6 |
| Qwen3-4B EAGLE-3 | 1.70, 1.72, 0.79 | 1.4 |

Development acceptance length of the Qwen3-8B DFlash drafter, geometric mean over its two targets:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.185 | **6.206** | 5.753 | 5.202 | 4.825 |
| Direct update $F_i + D_i$ | 5.880 | 6.089 | 6.236 | **6.322** | 6.068 |

Development acceptance length of the Qwen3-4B EAGLE-3 drafter, geometric mean over the three targets:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 5.921 | **6.160** | 6.136 | 6.032 | 5.580 |
| Direct update $F_i + D_i$ | 5.935 | 6.208 | **6.265** | 6.140 | 5.652 |

Best learning rate per drafter (best grid point of the geometric-mean development acceptance length):

| Drafter | Mean gain | Maps: best learning rate | Direct update: best learning rate |
|---|---:|---:|---:|
| Qwen3-4B DFlash | 9.4 | $10^{-4}$ | $10^{-3}$ |
| Qwen3-8B DFlash | 11.6 | $10^{-4}$ | $10^{-3}$ |
| Qwen3-4B EAGLE-3 | 1.4 | $10^{-4}$ | $3\times10^{-4}$ |

The maps' optimum stays at the same learning rate on all three drafters, while the direct update's optimum moves down with
smaller $F_i$ gains. This gives empirical evidence that the maps can be trained on a new drafter at the paper's learning rate, whereas direct
update needs a learning-rate sweep for each drafter.

**Tuned comparison.** With each parameterization's learning rate selected separately for each target on the dev split, each configuration was trained twice, on two independently drawn training sets of the same size and we report the mean on the original test prompts:

| Parameterization (32.8M parameters each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.373 | 2.144 | 1.105 | 1.429 |
| Direct update $F_i + D_i$ | 1.367 | 2.176 | 1.125 | 1.443 |

Tuned separately, the two match (HM column).

**Ranks and conditioning.** Every $F_i$ of the four drafters above is full rank, with $\kappa(F_i)$ between $1.8{\times}10^{4}$ and $1.6{\times}10^{6}$. Despite this conditioning, learning the maps by gradient descent through the frozen $F_i$ reaches the same throughput as
the tuned direct update.

## Weakness 2

> **Reviewer, Weakness 2:** Second, the strongest cross-model claims need more independent evaluation. Appendix A.2 explicitly states that the evaluation prompts in Tables 3–4 were used during method development. The fresh-prompt check is reassuring, but it covers only MATH and Chat for Qwen3-8B ← Qwen3-4B; it does not independently test code or the reverse/cross-family transfers. The limitation matters because transfer is sensitive to the fitting domain: for example, a NuminaMath fit achieves 0.777× native throughput on CodeAlpaca for that pair (Table 4), while cross-family transfer can fall substantially further below native. Thus, the near-native result is well supported for matched fitting conditions, but less so as a general claim about transfer.


We thank the reviewer for suggesting a fresh cohort evaluation to strengthen Relayspec's advantages.

**The transfer gains hold on untouched prompts** in all three directions, with the recipe fixed in advance. On five cohorts built for this rebuttal and never used for any design choice, the paper's checkpoints match or exceed their original-prompt throughput in every {pair, evaluation dataset} cell (except 1, explained below).

All evaluations in this reply use greedy decoding (temperature 0), and every paper value is taken from the temperature-0 rows of Tables 3/4.

**Five untouched cohorts.** We built five untouched 128-prompt cohorts: MATH, GSM8K, LiveCodeBench, CodeAlpaca and Chat. Throughput relative to the native drafter:

| Pair | Fit → evaluation set | Fresh prompts | Original prompts (paper, Tables 3/4) | Fresh − original |
|---|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | CodeAlpaca → CodeAlpaca | 0.947 | 0.936 | +0.011 |
| | CodeAlpaca → LiveCodeBench | 0.956 | 0.964 | −0.008 |
| | Chat → Chat | 1.006 | 0.993 | +0.013 |
| Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | 0.964 | 0.946 | +0.018 |
| | NuminaMath → GSM8K | 0.700 | 0.710 | −0.010 |
| | CodeAlpaca → LiveCodeBench | 0.941 | 0.950 | −0.009 |
| | CodeAlpaca → CodeAlpaca | 0.793 | 0.761 | +0.032 |
| | Chat → Chat | 0.606 | 0.665 | −0.059 |


The fits' own Chat source (UltraFeedback's ShareGPT subset) has no unused prompts left, so the untouched Chat cohort comes from UltraFeedback's UltraChat subset, a different prompt source from the Chat fits' training data. The native Llama3.1-8B drafter is known to have been trained on UltraChat and thus keeps its acceptance length there, while the mapped drafter's drops.

The paper's checkpoints for Qwen3-4B ← Qwen3-8B were not preserved, so this was refit with the exact paper recipe:

| Pair | Fit → evaluation set | Fresh prompts | Original prompts (retrained fit) | τ, original prompts (paper) | τ, original prompts (retrained fit) | Fresh − original |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B ← Qwen3-8B | CodeAlpaca → CodeAlpaca | 0.929 | 0.946 | 4.92 | 4.92 | −0.017 |
| | CodeAlpaca → LiveCodeBench | 0.912 | 0.891 | 5.50 | 5.49 | +0.021 |

Acceptance length does not depend on timing, so it compares the retrained fit with the paper's fit reliably.

All fresh evaluations above (barring Llama3.1-8B chat -> chat), match the original prompts (within 0.01 regression) or exceed them.

**Dependence on the fitting domain.** A single fit on mixed math, code and chat data removes most of it. All
mixed fits use Table 5's prompts. A mixed fit has the same size and number of updates as a per-workload fit, with a third of
the data from each domain.

For Qwen3-4B ← Qwen3-8B: newly trained mixed fit, evaluated on the original Tables 3/4 prompts. Throughput relative to the native drafter:

| Qwen3-4B ← Qwen3-8B | In-domain fit | Mixed fit | Mixed fit − in-domain fit |
|---|---:|---:|---:|
| MATH | **0.965** (NuminaMath) | 0.929 | −0.036 |
| GSM8K | **0.960** (NuminaMath) | 0.940 | −0.020 |
| LiveCodeBench | **0.882** (CodeAlpaca) | 0.868 | −0.014 |
| CodeAlpaca | 0.905 (CodeAlpaca) | **0.911** | +0.006 |
| Chat | 0.903 (UltraFeedback) | **0.913** | +0.010 |
| Overall Mean | 0.923 | 0.912 | −0.011 |

For the cross-family pair, evaluated on the original Tables 3/4 prompts:

| Llama3.1-8B ← Qwen3-4B | In-domain fit | Mixed fit | Mixed fit − in-domain fit |
|---|---:|---:|---:|
| MATH | **0.946** (NuminaMath) | 0.919 | −0.027 |
| GSM8K | **0.710** (NuminaMath) | 0.709 | −0.001 |
| LiveCodeBench | 0.950 (CodeAlpaca) | **0.960** | +0.010 |
| CodeAlpaca | 0.761 (CodeAlpaca) | **0.767** | +0.006 |
| Chat | **0.665** (UltraFeedback) | 0.652 | −0.013 |
| Overall Mean | 0.806 | 0.801 | −0.005 |

On all 480 Spec-Bench prompts (Table 5 protocol), throughput relative to the native drafter:

| Pair | Mixed fit |
|---|---:|
| Qwen3-8B ← Qwen3-4B | 0.994 |
| Qwen3-4B ← Qwen3-8B | 0.946 |
| Llama3.1-8B ← Qwen3-4B | 0.705 |

Mixed fit therefore comes close to the in-domain fit on every workload, without knowing the workload in advance. This result is despite the per-domain training data in the mixed dataset being 1/3rd of the in-domain fitting dataset. This control was done to match compute and training time. 

## Question 2

> **Reviewer, Question 2:** Can you provide a fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance? It would also help to specify which method-design choices were informed by the prompts used in Tables 3–4. These results would materially affect my confidence in the transfer claims.


Yes, gains hold on an untouched evaluation cohort (see: Weakness 2). The design choices used these prompts:

| Cross-model transfer | On which prompts | Tables 3–4 prompts used? | Holds on a fresh cohort? (see: Weakness 2) |
|---|---|---|---|
| Map architecture and training dataset size | 128 held-out NuminaMath problems from an initial math-transfer experiment | No | Yes |
| Qwen3-8B ← Qwen3-4B: 4,096 / 8,192 / 16,384 training examples; 25% / 50% / 100% position coverage; loss function; identity vs. Xavier initialization | Tables 3–4 prompts | Yes | Yes |
| Every other pair uses the above chosen recipe | — | No | Yes |