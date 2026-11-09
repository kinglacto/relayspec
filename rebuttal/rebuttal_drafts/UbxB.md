# Rebuttal: Reviewer UbxB

Approved points only. Each section quotes the reviewer exactly, followed by our reply.

## Weakness 1

> First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

We thank the reviewer for this precise analysis. We first restate RelaySpec's main contribution. A single adaptation
interface, with the same architecture, transfers a frozen drafter both to targets of the **same** hidden width
(LoRA-adapted targets) and to targets of a **different** hidden width (replacement targets, including across model
families). Within that setting, at equal width the two parameterizations indeed share a function class; we prove this
below and confirm it with a separately tuned control. The analysis also shows what the map
parameterization provides. Its training is invariant to the scale of the frozen drafter weights, which makes it less
sensitive to the learning rate, and markedly so across widths (Proposition 1). Across widths, it is the general form of any learned linear
interface to the new target.

**Equivalence at equal width.** Write the merged block of stream $i$ as $M_i = F_iW_i$ (maps) or $M_i = F_i + D_i$
(direct update). If $F_i$ is invertible, then

$$W_i \;\longmapsto\; D_i = F_i\,(W_i - I), \qquad D_i \;\longmapsto\; W_i = I + F_i^{-1}D_i$$

is a bijection, so both parameterizations represent exactly the same set of merged projections. All five fusion blocks of
the released Qwen3-4B DFlash drafter are invertible, with $\sigma_{\min}(F_i)$ between $1.7\times10^{-4}$ and
$1.3\times10^{-3}$.

**Across widths.** For a target of hidden width $d_t \neq d_r$, the block $F_i \in \mathbb{R}^{d_d\times d_r}$ cannot read
the new features; for example, $d_r = 2{,}560$ against $d_t = 4{,}096$ for Qwen3-8B. Transfer therefore requires a
learned input interface. Any linear one, including a directly trained projection $G_i \in \mathbb{R}^{d_d\times d_t}$,
satisfies

$$G_i = F_iW_i \quad\text{with}\quad W_i = F_i^{-1}G_i \in \mathbb{R}^{d_r\times d_t}.$$

RelaySpec's maps are therefore the general linear form, written in the original target's feature space, where Eq. 5
supervises every stream.

**Tuned comparison at equal width.** We re-ran the comparison with each parameterization's learning rate selected
separately on a development split. The grid is log-spaced around the paper's learning rate, from $3\times10^{-5}$ to
$3\times10^{-3}$. Each configuration was trained twice, on two independently drawn training sets of the same size, and we
report the mean on the original test prompts:

| Parameterization (32.8M parameters each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update $F_i + D_i$ | 1.326 | 2.341 | 1.113 | 1.443 |

Tuned separately, the two match (HM 1.440 vs 1.443), as the equivalence predicts. This includes KiCad, as the reviewer
anticipated: with its own learning rate the direct update reaches $2.341\times$ against $2.191\times$ for the maps. This
reverses the +107.5% vs +36.7% gap of Table 21, which arose from evaluating both at a single learning rate. We will
report this tuned comparison in place of the single-learning-rate ablation. Where the two differ is in how much tuning
they need.

**What the map parameterization provides: robustness to the learning rate.**

*Proposition 1 (scale invariance).* Let $L(M)$ be the loss as a function of the merged projection
$M = [M_1,\dots,M_5]$. The fused context passes through RMSNorm, so $L(sM) = L(M)$ for every $s > 0$. Rescale the frozen
blocks, $F \mapsto sF$. Then:
1. **Maps:** $L(sF\,W) = L(F\,W)$ for every $W$, so the training problem in $W$, and hence its optimal learning rate, does
   not depend on $s$.
2. **Direct update:** $L(sF + D) = L\!\left(F + D/s\right)$, so training $D$ with Adam at learning rate $\eta$ is the
   original problem in $\tilde D = D/s$ at learning rate $\eta/s$. The optimal learning rate of the direct update scales
   with the magnitude of $F$.

*Proof.* $\mathrm{RMSNorm}(s\,x) = \mathrm{RMSNorm}(x)$ for $s>0$ (up to its $\epsilon$), which gives $L(sM) = L(M)$.
- **Part 1** follows from $sF\,W = s\,(F\,W)$.
- **Part 2:** $sF + D = s\,(F + D/s)$, and $\nabla_D L = \tfrac{1}{s}\,\nabla_{\tilde D} L$. Adam's update
  $\Delta = -\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$ is invariant to rescaling the gradient (up to $\epsilon$). So a step of
  size $\eta$ in $D$ is a step of size $\eta/s$ in $\tilde D$. $\blacksquare$

A map's learning rate is thus measured relative to the identity, independently of the magnitude of the drafter's frozen
weights, whereas a direct update's learning rate must be matched to that magnitude. The measurements confirm it. Each
grid is log-spaced around the learning rate the paper uses in that setting: $10^{-4}$ for LoRA targets and $10^{-3}$ for
cross-model transfer. The tables report mean acceptance length on the development split, as a geometric mean over
targets, with only the learning rate varied:

| Equal width (Qwen3-4B LoRA targets) | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ | Worst / best |
|---|---:|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 | 0.87 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 | 0.82 |

| Across widths (Qwen3-8B ← Qwen3-4B) | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ | $10^{-2}$ | Worst / best |
|---|---:|---:|---:|---:|---:|---:|
| Maps $W_i$, from $W_i^0 = [I\;\,0]$ | 3.48 | 4.38 | 4.86 | **4.95** | 4.90 | 0.70 |
| Directly trained $G_i$, from $G_i^0 = [F_i\;\,0] = F_i[I\;\,0]$ | 2.35 | 3.43 | 4.49 | 4.97 | **5.07** | 0.46 |

In both settings the direct parameterization's optimum lies at a larger learning rate than the maps': $10\times$ larger at
equal width and $3.3\times$ larger across widths, as Proposition 1 predicts. Away from its optimum the direct
parameterization degrades faster, most strongly across widths. There, the maps stay within 2% of their best from
$10^{-3}$ to $10^{-2}$, while the direct projection loses up to 54% and reaches or slightly exceeds the maps' level only at
the largest learning rates. RelaySpec is therefore far less dependent on a learning-rate search, which matters when one
drafter is adapted to many targets.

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

**Sensitivity.** The direct update is more sensitive to the learning rate than the maps, and its optimum is shifted
to a $10\times$ larger learning rate, as Proposition 1 (our reply to Weakness 1) predicts. The table reports mean
acceptance length on the development split, as a geometric mean over the three LoRA targets, with only the learning rate
varied:

| Learning rate | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ | Worst / best |
|---|---:|---:|---:|---:|---:|---:|
| Maps $F_iW_i$ | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 | 0.87 |
| Direct update $F_i + D_i$ | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 | 0.82 |

The maps reach their best at the paper's learning rate. The direct update needs $10\times$ more. Across widths the
difference is larger: worst/best 0.70 for the maps against 0.46 for a directly trained projection (second table in our
reply to Weakness 1).

**Tuned comparison.** Tuned separately and evaluated on the test prompts, the two match (HM 1.440 vs 1.443; table in our
reply to Weakness 1).

**Ranks and conditioning.** All five blocks $F_i$ of the Qwen3-4B DFlash drafter are full rank, with
$\sigma_{\min}(F_i)$ between $1.7\times10^{-4}$ and $1.3\times10^{-3}$ and condition numbers $\kappa(F_i)$ between
$3.6\times10^{4}$ and $1.2\times10^{6}$. Despite this conditioning, learning the maps by gradient descent through the
frozen $F_i$ reaches the same throughput as the tuned direct update.

**What is specific to learning $W_i$.** At equal width the function class is the same. Learning $W_i$ makes the
optimization invariant to the scale of the frozen drafter weights (Proposition 1), so one learning rate serves across
blocks and drafters of different weight scale. Across widths, $W_i$ is the general form of any learned linear interface, written in the original
target's feature space, where each stream has its own supervised target.

## Question 2

> Can you provide a fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance? It would also help to specify which method-design choices were informed by the prompts used in Tables 3–4. These results would materially affect my confidence in the transfer claims.

Yes. The untouched code cohorts and the reverse and cross-family directions are given above. Every pair evaluated there
changes the target's hidden width, and one also changes the model family and tokenizer. These are exactly the transfers
that no update of the drafter's own fusion projection can perform, and that RelaySpec's learned input interface handles:
- Qwen3-8B ← Qwen3-4B: target width 4,096, drafter width 2,560; 0.96–1.01× native on untouched prompts.
- Qwen3-4B ← Qwen3-8B: target width 2,560, drafter width 4,096; 0.91–0.97× native.
- Llama3.1-8B ← Qwen3-4B: target width 4,096, drafter width 2,560, different tokenizer; up to 0.97× native.

The design choices used these prompts as follows:
- The map placement, initialization, the 25% position coverage and the loss form were chosen on 128 held-out NuminaMath
  problems that do not overlap Tables 3–4.
- The Table 3–4 Qwen3-8B ← Qwen3-4B cohorts informed only that pair's training size, the comparison of 25% against 50%
  and 100% coverage, and the objective comparison. Appendix A.2 discloses this.
- Qwen3-4B ← Qwen3-8B, Llama3.2-3B ← Llama3.1-8B and Llama3.1-8B ← Qwen3-4B reuse that recipe without any re-selection.
- The matched-domain Chat and CodeAlpaca cohorts were frozen before fitting and used only for the final evaluation.
- The five fresh cohorts above were built after the recipe was frozen and never used for any choice.

We will add the fresh-cohort table and this provenance list to Appendix A.2.
