# Rebuttal: Reviewer UbxB

Approved points only. Each section quotes the reviewer exactly, followed by our reply.

## Weakness 1

> First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

We thank the reviewer for this precise analysis. We agree that in the same-width setting the two parameterizations
coincide, and we now show this formally and empirically. The same argument also settles RelaySpec's main setting, target
replacement across hidden widths: there, any learned linear interface to the new target is equivalent to RelaySpec's
maps.

**Equivalence at equal width.** Write the merged block as F_iW_i (maps) or F_i + D_i (direct update). If F_i is
invertible, D_i = F_i(W_i − I) is a bijection, so both represent the same set of merged projections. All five fusion
blocks of the released Qwen3-4B DFlash drafter are full rank (smallest singular values 1.7×10⁻⁴ to 1.3×10⁻³), so the
condition holds.

**Across widths.** F_i accepts only 2,560-dimensional inputs, so a target of another width (e.g. Qwen3-8B, 4,096)
needs a learned input interface. Any linear one, including a directly trained projection G_i ∈ ℝ^{2560×4096}, equals
F_iW_i with W_i = F_i⁻¹G_i. RelaySpec's maps are therefore the general linear form, written in the original target's
feature space, where Eq. 5 supervises every stream.

This learned interface carries the drafter across widths and model families. On prompts never used during development
(details in our reply to Weakness 2):
- Qwen3-8B ← Qwen3-4B: target width 4,096, drafter width 2,560; 0.96–1.01× native.
- Qwen3-4B ← Qwen3-8B: target width 2,560, drafter width 4,096; 0.91–0.97× native.
- Llama3.1-8B ← Qwen3-4B: target width 4,096, drafter width 2,560, different tokenizer; up to 0.97× native.

**Tuned comparison at equal width.** We re-ran the comparison with each parameterization's learning rate selected
separately on a development split. The grid is log-spaced around the paper's learning rate, from 3×10⁻⁵ to 3×10⁻³. Each
configuration was trained twice, on two independently drawn training sets of the same size, and we report the mean on
the original test prompts:

| Parameterization (32.8M parameters each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps F_iW_i | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update F_i + D_i | 1.326 | 2.341 | 1.113 | 1.443 |

Tuned separately, the two match (HM 1.440 vs 1.443), as the equivalence predicts. This includes KiCad, as the reviewer
anticipated: with its own learning rate the direct update reaches 2.341× against 2.191× for the maps. This reverses the
+107.5% vs +36.7% gap of Table 21, which arose from evaluating both at a single learning rate. We will report this tuned
comparison in place of the single-learning-rate ablation.

**Why a single learning rate is not a neutral comparison.** The fusion output is RMS-normalized, so a map update is
measured relative to the identity, while a direct update is measured in the units of F_i's weights. A single learning rate
is therefore not the same effective step for both. Formally:
- Let L(M) be the loss as a function of the merged projection M. RMSNorm is invariant to positive scaling, so
  L(sM) = L(M) for every s > 0.
- Rescale the frozen blocks F ↦ sF. For the maps, the objective is unchanged: L(sFW) = L(FW). The training problem in W,
  and hence its best learning rate, does not depend on s.
- For the direct update, L(sF + D) = L(F + D/s). Training D at learning rate η is the original problem in the variable
  D/s with steps of size η/s, because Adam's update is invariant to the gradient's scale (up to its ε). The best
  learning rate of the direct update therefore scales with the magnitude of F. ∎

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

**Sensitivity.** The direct update is strongly dependent on the learning rate, and the maps are less sensitive. On the
development split, with only the learning rate changed:

| Learning rate | 3×10⁻⁵ | 10⁻⁴ | 3×10⁻⁴ | 10⁻³ | Range of HM |
|---|---:|---:|---:|---:|---:|
| Direct update F_i + D_i | 1.190 | 1.302 | 1.412 | 1.431 | 1.190–1.431 |
| Maps F_iW_i | 1.355 | 1.451 | 1.382 | 1.296 | 1.296–1.451 |

The direct update's best learning rate is 10–30× larger than the maps'. As shown in our reply to Weakness 1, this follows
from the RMS-normalized fusion output: the direct update's best learning rate scales with the magnitude of F_i, whereas
the maps' does not.

**Tuned comparison.** Tuned separately and evaluated on the test prompts, the two match (HM 1.440 vs 1.443; table in our
reply to Weakness 1).

**Ranks and conditioning.** All five F_i blocks of the Qwen3-4B DFlash drafter are full rank, with smallest singular values
1.7×10⁻⁴ to 1.3×10⁻³ and condition numbers 3.6×10⁴ to 1.2×10⁶. Despite this poor conditioning, learning the maps by
gradient descent through the frozen F_i reaches the same throughput as the tuned direct update.

**What is specific to learning W_i.** At equal width the function class is the same. What differs is that a map update is
measured relative to the identity, so its training does not depend on the scale of F_i. Across widths, the maps are the
general form of any learned linear interface, written in the original target's feature space, where each stream has its
own supervised target.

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
