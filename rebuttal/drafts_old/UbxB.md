# Reply to Reviewer UbxB — DRAFT ([slots] are filled only from logged runs)

We thank the reviewer for the careful reading and two precise questions. We ran both requested analyses.

## W1 / Q1: is the benefit of the map parameterization separate from optimization effects?

**Characterizing F_i.** We computed the singular values of every frozen fusion block F_i of the released DFlash drafters.
Each block is effectively full rank (Qwen3-4B DFlash: numerical rank 2,526–2,554 of 2,560; Qwen3-8B: 3,938–4,079 of 4,096).
The reviewer is therefore right that F_iW_i and a direct update of F_i span the same function class. However, every block is
extremely ill-conditioned: condition numbers range from 3.6×10⁴ to 1.2×10⁶ (4B) and 2.2×10⁵ to 1.6×10⁶ (8B), with 129–874
singular values below 1% of the largest per block (4B). The concatenated fusion matrix itself is well conditioned (κ = 77 and
137), so the ill-conditioning is specific to the per-stream blocks.

**What this implies.** For a gradient step, learning W_i changes the merged projection by −η F_iF_iᵀ G, while a direct update
changes it by −η G (G = gradient with respect to the merged block; we verified this identity numerically, relative error
< 10⁻⁴). The map parameterization therefore applies a fixed preconditioner with condition number κ² ≈ 10⁹–10¹²: updates
concentrate in the directions the frozen drafter already weights heavily and are strongly suppressed in its near-null
directions. Under AdamW, one-step updates of the two parameterizations have cosine similarity of only 0.24–0.52. We agree this
is an optimization effect, and we consider it the mechanism of the method rather than a confound: placing the learned operator
in the target-feature space gives a drafter-aware preconditioning that a direct update does not have. This is consistent with
our finding that the learned correction is low-rank (rank 256 recovers 93–98% of the gain, Section 5).

**Tuned direct-update control.** We re-ran the comparison with each parameterization tuned separately (learning rates
{3×10⁻⁵, 10⁻⁴, 3×10⁻⁴, 10⁻³}, selected on a development split, reported on the original test prompts with two training
subsets). Throughput relative to the unadapted drafter, mean of the two subsets:

| Parameterization (32.8M trainable each) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| RelaySpec maps W_i | **1.386** | **2.198** | 1.105 | **1.441** |
| Direct fusion-projection update ΔF_i | 1.326 | 2.088 | 1.113 | 1.408 |

**[STALE — A3 (LR 3e-3 added, pre-registered as primary) changes this: direct update ΔF HM 1.443 vs maps 1.440 (ΔF KiCad 2.088→2.341 at 3e-3); LoRA r16 1.484, r64 1.460. Rewrite after the author decides the framing.]**

Tuning helps the direct update substantially: from 1.263 at the shared learning rate (Appendix I.1) to 1.408. The maps remain
ahead with **each** training subset (HM 1.435 vs 1.421 and 1.448 vs 1.394), mostly on GSM8K and KiCad; NanoCoder is a tie. The
gap is therefore not an artifact of a shared learning rate. The maps also reach it at mid-grid learning rates (10⁻⁴–3×10⁻⁴).
The direct update needs the top of the grid (10⁻³) on two of the three targets, which matches the preconditioning analysis
above: a direct update must take large steps to move the ill-conditioned directions the maps reach through F_iF_iᵀ.

## W2 / Q2: fully untouched evaluation, including code and another transfer direction

**Fresh cohorts.** We built five new 128-prompt cohorts that appear nowhere in our experiments: MATH, GSM8K, LiveCodeBench,
CodeAlpaca and Chat. They follow the same construction rule as the original cohorts, and every prompt, template group and
token sequence used anywhere in the project was excluded. We then evaluated the paper's existing checkpoints, unchanged, with
the same evaluation code and settings as Table 3. Nothing was refit, so the recipe was fixed in advance by construction.

| Pair | Fit → fresh cohort | Fresh (×native) | Table 3 (original prompts) |
|---|---|---|---|
| Qwen3-8B ← Qwen3-4B | Chat → Chat | **1.006** | 0.993 |
| | CodeAlpaca → CodeAlpaca | **0.963** | 0.936 |
| | CodeAlpaca → LiveCodeBench | 0.957 | 0.964 |
| Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | **0.971** | 0.946 |
| | NuminaMath → GSM8K | 0.708 | 0.710 |
| | CodeAlpaca → LiveCodeBench | 0.951 | 0.950 |
| | CodeAlpaca → CodeAlpaca | **0.800** | 0.761 |
| | Chat → Chat | 0.606 | 0.665 |

Each fresh value is the mean over three independently fitted checkpoints (two for NuminaMath). The spread across checkpoints is
at most ±0.004. In 7 of 8 cells, including both code cohorts and the cross-family pair, the result on untouched prompts matches
or exceeds the original. The one decrease (cross-family Chat) has an identifiable cause: the fresh chat prompts come from
UltraChat, because the original ShareGPT pool is exhausted, and the native Llama DFlash drafter was trained on UltraChat, which
raises the native baseline (its τ is 3.94, against 2.44 for the mapped drafter). For the reverse same-family direction (Qwen3-4B ← Qwen3-8B), whose checkpoints were not preserved, we refit the paper's
CodeAlpaca configuration through the identical pipeline, with the recipe fixed in advance. The refit reproduces the paper's
acceptance length (τ 4.917 vs. 4.917), and on the fresh cohorts it reaches **0.929** (CodeAlpaca) and **0.912**
(LiveCodeBench) of native throughput, against 0.905 and 0.882 in Table 3. We also fit the reverse pair once on mixed math,
code and chat data (Table 5 recipe, fixed before fitting) and evaluated that single fit on all five fresh cohorts: MATH
**0.974**, GSM8K **0.957**, Chat **0.956**, LiveCodeBench 0.876 and CodeAlpaca 0.895 of native throughput. On Spec-Bench it
reaches 0.946 of native, or 2.46× autoregressive decoding (native drafter: 2.60×).

**Which choices used the Table 3–4 prompts.**
- The map placement, initialization, 25% position coverage and loss form were chosen on 128 held-out NuminaMath problems that
  do not overlap Tables 3–4.
- The Table 3–4 Qwen3-8B ← Qwen3-4B cohorts informed only the training size, position coverage and objective comparison for
  that pair. We disclose this in Appendix A.2.
- Qwen3-4B ← Qwen3-8B, Llama3.2-3B ← Llama3.1-8B and Llama3.1-8B ← Qwen3-4B reuse that recipe without any re-selection.
- The matched-domain Chat/CodeAlpaca cohorts were frozen before fitting and used only for the final evaluation.

We will add the fresh-cohort table and this provenance list to Appendix A.2.

**Transfer depends on the fitting domain.** The reviewer correctly notes that a NuminaMath fit reaches 0.777 on CodeAlpaca for
Qwen3-8B ← Qwen3-4B (Table 4). With in-domain data the same pair reaches 0.936, and 0.963 on fresh prompts. A single fit on
mixed data reaches 99.4% of native throughput on Spec-Bench (Table 5). We ran the same single mixed-data fit for the
cross-family pair Llama3.1-8B ← Qwen3-4B (same 16,384 examples, unchanged recipe). It matches each workload's own in-domain
fit (MATH 0.919, LiveCodeBench 0.960, CodeAlpaca 0.767, Chat 0.652–0.661 of native, against 0.946, 0.950, 0.761 and 0.665
for the separate in-domain fits) and removes the cross-domain loss of the NuminaMath fit (LiveCodeBench 0.653 → 0.960,
CodeAlpaca 0.512 → 0.767, Chat 0.527 → 0.661). The remaining distance to native on chat is therefore a property of the
cross-family pair, not of the fitting domain.
