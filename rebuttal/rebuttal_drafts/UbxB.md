# Rebuttal: Reviewer UbxB

Approved points only. Each section quotes the reviewer exactly, followed by our reply.

## Weakness 1

> First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

We thank the reviewer for this precise analysis. RelaySpec's goal is to adapt a frozen drafter quickly, and with
little training data, when its target changes: each LoRA-target fit in Table 21 uses 4,096 rollouts and 512 updates. It
does so by learning a linear map $W_i$ on each target-feature stream, and we prove below that this loses no
expressiveness: for every update of a fusion block there exists a linear map that produces the same merged projection.
The reviewer proposes an alternative parameterization of the same adaptation, the direct update $F_i + D_i$.
Proposition A below shows why the two require different learning rates; once each is tuned, they match, as two exactly
equivalent parameterizations must.

**For every direct update there exists an equivalent linear map.** Write the merged block of stream $i$ as
$M_i = F_iW_i$ (maps) or $M_i = F_i + D_i$ (direct update). If $F_i$ is invertible, then

$$W_i \;\longmapsto\; D_i = F_i\,(W_i - I), \qquad D_i \;\longmapsto\; W_i = I + F_i^{-1}D_i$$

is a bijection, so both parameterizations represent exactly the same set of merged projections. All drafters we
examined were found to have full-rank fusion blocks: the Qwen3-4B, Qwen3-8B and Llama-3.1-8B DFlash drafters and the
Qwen3-4B EAGLE-3 drafter (`torch.linalg.matrix_rank`, FP64).

**Why the two parameterizations need different learning rates.**

**Setup.** The drafter reads the target only through the fused context
$$
c \;=\; \mathrm{RMSNorm}\!\Big(\sum_{i=1}^{5} M_i\, h_i\Big),
\qquad
\mathrm{RMSNorm}(z) \;=\; g \odot \frac{z}{\sqrt{\tfrac{1}{d}\lVert z\rVert^2 + \epsilon}} ,
$$
where $M_i$ is the merged block of stream $i$. Let $L(M)$ denote the training loss as a function of $M = [M_1,\dots,M_5]$.

*Lemma (the loss ignores the scale of $M$).* For every $s > 0$ (neglecting the small constant $\epsilon$),
$$
\mathrm{RMSNorm}(s\,z) \;=\; g \odot \frac{s\,z}{\sqrt{\tfrac{s^2}{d}\lVert z\rVert^2}} \;=\; \mathrm{RMSNorm}(z)
\quad\Longrightarrow\quad
L(sM) \;=\; L(M).
$$
Differentiating both sides with respect to $M$ (chain rule on the left):
$$
s\,\nabla L(sM) \;=\; \nabla L(M)
\quad\Longrightarrow\quad
\nabla L(sM) \;=\; \tfrac{1}{s}\,\nabla L(M).
$$

*Proposition A.* Rescale the frozen fusion blocks, $F \mapsto sF$ with $s > 0$. By the lemma this leaves the drafter
unchanged. Then:
1. **Maps.** The training problem in $W$ is unchanged, with identical gradients. Every optimizer, at every learning rate,
   follows the same trajectory, so the optimal learning rate does not depend on $s$.
2. **Direct update.** Training $D$ at learning rate $\eta$ on the rescaled drafter is identical to training it at
   learning rate $\eta/s$ on the original drafter. Hence the optimal learning rate scales with $F$:
   $$\eta^{*}(s) \;=\; s\,\eta^{*}(1).$$

*Proof of 1.* The map loss on the rescaled drafter is
$$
\ell_s(W) \;=\; L(sF\,W) \;=\; L(F\,W) \;=\; \ell_1(W).
$$
Its gradient is also unchanged:
$$
\nabla_W \ell_s(W) \;=\; (sF)^{\top}\,\nabla L(sF\,W) \;=\; (sF)^{\top}\,\tfrac{1}{s}\,\nabla L(F\,W) \;=\; F^{\top}\,\nabla L(F\,W) \;=\; \nabla_W \ell_1(W).
$$
From the same initialization $W_0 = \tilde W_0 = I$, by induction over steps $t$,
$$
g_t = \tilde g_t
\;\Longrightarrow\;
m_t = \tilde m_t,\quad v_t = \tilde v_t,\quad W_t = \tilde W_t \qquad \forall t,
$$
and $\lVert g_t\rVert = \lVert \tilde g_t\rVert$, so gradient clipping acts identically in both runs.

*Proof of 2.* Let $\tilde D = D/s$. The direct-update loss on the rescaled drafter is
$$
\ell_s(D) \;=\; L(sF + D) \;=\; L\big(s\,(F + D/s)\big) \;=\; L(F + \tilde D) \;=\; \ell_1(\tilde D),
$$
so the gradients satisfy
$$
\nabla_D\, \ell_s(D) \;=\; \tfrac{1}{s}\,\nabla_{\tilde D}\, \ell_1(\tilde D).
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
the step Adam computes on the original problem ($\epsilon = 10^{-8} \ll \sqrt{\hat{\tilde v}}$). Dividing the update of
$D$ by $s$:
$$
D \;\leftarrow\; D - \eta\, u
\quad\Longleftrightarrow\quad
\tfrac{D}{s} \;\leftarrow\; \tfrac{D}{s} - \tfrac{\eta}{s}\, u
\quad\Longleftrightarrow\quad
\tilde D \;\leftarrow\; \tilde D - \tfrac{\eta}{s}\, u .
$$
This is Adam on the original problem at learning rate $\eta/s$, from the same initialization $\tilde D^{(0)} = 0$. The
trained drafters coincide, $sF + D = s\,(F + \tilde D)$, so with $A_s(\eta)$ the acceptance length after training at
rate $\eta$ on $sF$:
$$
A_s(\eta) \;=\; A_1(\eta/s)
\quad\Longrightarrow\quad
\eta^*(s) \;=\; s\,\eta^*(1).
$$
The equivalence is exact with weight decay $0$, as in our recipe, while gradient clipping is inactive. $\blacksquare$

A map's learning rate is thus measured relative to the identity, independently of the magnitude of the drafter's frozen
weights, whereas a direct update's learning rate must be matched to that magnitude. The measurements confirm it. The grid
is log-spaced around the paper's learning rate for LoRA targets ($10^{-4}$). The table reports mean acceptance length on
the development split, as a geometric mean over the three targets, with only the learning rate varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

The maps reach their best at the paper's learning rate. The direct update's optimum lies at a $10\times$ larger learning
rate, as part 2 of Proposition A predicts: its learning rate has to be matched to the scale of $F$, whereas a map's
learning rate does not.

**Direct test of Proposition A.** We multiplied the frozen fusion of the Qwen3-4B DFlash drafter by $s = 8$ and
$s = 1/8$. This leaves the drafter's function unchanged but changes its weight scale. We then retrained both
parameterizations on the same data, each target at its own $s = 1$ development-selected learning rate. Development
acceptance length, geometric mean over the three targets:

| | $s = 1$ | $s = 8$ | $s = 1/8$ |
|---|---:|---:|---:|
| Maps, same learning rate | 7.19 | 7.16 | 7.14 |
| Direct update, same learning rate | 7.11 | 6.20 | 6.84 |
| Direct update, learning rate $\times s$ | 7.11 | 7.09 | 7.22 |

The maps need no retuning. At its previous learning rate the direct update loses up to 13% of its acceptance length,
and multiplying the learning rate by $s$ recovers it (7.09 and 7.22 against 7.11), as part 2 predicts.

**Tuned comparison.** We re-ran the comparison with each parameterization's learning rate selected separately on
the development split (grid above). Each configuration was trained twice, on two independently drawn training sets of the same size, and we
report the mean on the original test prompts:

| Parameterization (32.8M parameters each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update $F_i + D_i$ | 1.326 | 2.341 | 1.113 | 1.443 |

Tuned separately, the two match (HM 1.440 vs 1.443), as two exactly equivalent parameterizations must. This includes
KiCad: with its own learning rate the direct update reaches $2.341\times$ against $2.191\times$ for the maps. This
reverses the +107.5% vs +36.7% gap of Table 21, which arose from training both at the maps' learning rate, $10\times$
below the direct update's optimum. We will report this tuned comparison in place of the single-learning-rate ablation.

## Weakness 2

> Second, the strongest cross-model claims need more independent evaluation. Appendix A.2 explicitly states that the evaluation prompts in Tables 3–4 were used during method development. The fresh-prompt check is reassuring, but it covers only MATH and Chat for Qwen3-8B ← Qwen3-4B; it does not independently test code or the reverse/cross-family transfers. The limitation matters because transfer is sensitive to the fitting domain: for example, a NuminaMath fit achieves 0.777× native throughput on CodeAlpaca for that pair (Table 4), while cross-family transfer can fall substantially further below native. Thus, the near-native result is well supported for matched fitting conditions, but less so as a general claim about transfer.

We thank the reviewer for this suggestion. We now provide fully independent evaluation for code and for both additional
transfer directions, with the recipe fixed in advance.

**Five untouched cohorts.** We built five new 128-prompt cohorts: MATH, GSM8K, LiveCodeBench, CodeAlpaca and Chat. They
follow the original construction rules, and every prompt, template group and token sequence used anywhere in the
project was excluded. We evaluated the paper's existing checkpoints unchanged, so their recipe was fixed in advance by
construction. For the reverse direction, whose checkpoints were not preserved, we fitted new maps with the paper's recipe
fixed before fitting. Throughput relative to the native drafter:

| Pair | Fit → fresh cohort | Fresh prompts | Original prompts (Tables 3/4) |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | Chat → Chat | **1.006** | 0.993 |
| | CodeAlpaca → CodeAlpaca | **0.963** | 0.936 |
| | CodeAlpaca → LiveCodeBench | 0.957 | 0.964 |
| Qwen3-4B ← Qwen3-8B (new fits) | CodeAlpaca → CodeAlpaca | **0.929** | 0.905 |
| | CodeAlpaca → LiveCodeBench | **0.912** | 0.882 |
| | Mixed → MATH | **0.974** | 0.965 |
| | Mixed → GSM8K | 0.957 | 0.960 |
| | Mixed → Chat | **0.956** | 0.903 |
| Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | **0.971** | 0.946 |
| | NuminaMath → GSM8K | 0.708 | 0.710 |
| | CodeAlpaca → LiveCodeBench | 0.951 | 0.950 |
| | CodeAlpaca → CodeAlpaca | **0.800** | 0.761 |
| | Chat → Chat | 0.606 | 0.665 |

In 12 of 13 cells, the untouched prompts match the original prompts (within 0.01) or exceed them. This covers both code
cohorts, the reverse direction and the cross-family pair. The one decrease, cross-family Chat, has an identifiable cause:
- The fresh chat prompts come from UltraChat, because the original ShareGPT pool is exhausted.
- The native Llama-3.1-8B DFlash drafter was trained on UltraChat. That raises the native baseline: its acceptance length
  is 3.94, against 2.44 for the mapped drafter.

**Dependence on the fitting domain.** One fit on mixed math, code and chat data removes it.
- For Llama3.1-8B ← Qwen3-4B, a single mixed fit with the unchanged recipe matches each workload's own in-domain fit:
  LiveCodeBench 0.960, CodeAlpaca 0.767, Chat 0.661, against 0.950, 0.761 and 0.665. It also recovers the NuminaMath
  fit's cross-domain losses: LiveCodeBench 0.653 → 0.960, CodeAlpaca 0.512 → 0.767, Chat 0.527 → 0.661.
- For Qwen3-4B ← Qwen3-8B, the mixed fit in the table above holds at 0.96–0.97 on fresh MATH, GSM8K and Chat.
- For Qwen3-8B ← Qwen3-4B, one mixed fit reaches 0.994× native on Spec-Bench (Table 5).

The near-native result therefore does not depend on matching the fitting domain to the workload.

## Question 1

> In Table 21, how sensitive is the direct fusion-projection baseline to its learning rate or optimizer settings? Can you report a tuned comparison and, ideally, the ranks or conditioning of the frozen F_i blocks? This would clarify what advantage is specific to learning W_i.

**Sensitivity.** The direct update's optimum is shifted to a $10\times$ larger learning rate, as Proposition A (our reply
to Weakness 1) predicts. The table reports mean acceptance length on the development split, as a geometric mean over the
three LoRA targets, with only the learning rate varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

The maps reach their best at the paper's learning rate. The direct update needs a $10\times$ larger one.

**Tuned comparison.** Tuned separately and evaluated on the test prompts, the two match (HM 1.440 vs 1.443; table in our
reply to Weakness 1).

**Ranks and conditioning.** Every fusion matrix $F$ and every block $F_i$ of all three released DFlash drafters
(Qwen3-4B, Qwen3-8B, Llama-3.1-8B) is full rank, and so is the Qwen3-4B EAGLE-3 fusion (`torch.linalg.matrix_rank`,
FP64). The blocks $F_i$ of the Qwen3-4B DFlash drafter have condition numbers $\kappa(F_i)$ between $3.6\times10^{4}$
and $1.2\times10^{6}$. Despite this conditioning, learning the maps by gradient descent through the frozen $F_i$ reaches
the same throughput as the tuned direct update.

**What is specific to learning $W_i$.** At equal width the function class is the same. Learning $W_i$ makes the
optimization invariant to the scale of the frozen drafter weights (Proposition A), so one learning rate serves across
blocks and drafters of different weight scale. Across widths, $W_i$ is the learned input interface that lets the frozen
drafter read a target of another width, written in the original target's feature space, where each stream has its own
supervised target.

## Question 2

> Can you provide a fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance? It would also help to specify which method-design choices were informed by the prompts used in Tables 3–4. These results would materially affect my confidence in the transfer claims.

Yes. The untouched code cohorts and the reverse and cross-family directions are given above, and every pair evaluated
there changes the target's hidden width. The design choices used these prompts as follows:
- The map placement, initialization, the 25% position coverage and the loss form were chosen on 128 held-out NuminaMath
  problems that do not overlap Tables 3–4.
- The Table 3–4 Qwen3-8B ← Qwen3-4B cohorts informed only that pair's training size, the comparison of 25% against 50%
  and 100% coverage, and the objective comparison. Appendix A.2 discloses this.
- Qwen3-4B ← Qwen3-8B, Llama3.2-3B ← Llama3.1-8B and Llama3.1-8B ← Qwen3-4B reuse that recipe without any re-selection.
- The matched-domain Chat and CodeAlpaca cohorts were frozen before fitting and used only for the final evaluation.
- The five fresh cohorts above were built after the recipe was frozen and never used for any choice.

We will add the fresh-cohort table and this provenance list to Appendix A.2.
