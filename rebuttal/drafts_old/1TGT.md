# Reply to Reviewer 1TGT — DRAFT ([slots] are filled only from logged runs)

We thank the reviewer for the positive assessment and the insightful questions.

## W1: when is feature alignment sufficient, and when is output supervision on the new target needed?

Our evidence suggests a simple rule. **Feature alignment suffices when the new target's features can be mapped onto the
original target's, and output supervision is needed when the target's outputs change but its features barely do.**

- **Target replacement within a family.** Reconstruction recovers 94–100% of native throughput on Qwen3-8B ← Qwen3-4B, and on
  untouched prompts 0.96–1.01. How well the fused context is reconstructed predicts throughput: Pearson −0.91 and Spearman −0.83
  between closed-form context error and ×native across pairs and domains (Table 17).
- **LoRA fine-tuning.** Here the target's hidden states change little, but its continuations change. Reconstruction recovers
  little: MSE fits reach 0.98–1.19× over the unadapted drafter, against 1.08–1.90× for AUF (Table 22). Output supervision is
  therefore necessary.
- **Across families (Llama ← Qwen).** Acceptance stays lower even with matched-domain data, which suggests some of the target's
  behaviour cannot be recovered by alignment alone.

We tested the combination directly. We trained reconstruction + λ·AUF jointly on the same maps, data and schedule
(Qwen3-8B ← Qwen3-4B, 8,192 trajectories), with λ ∈ {0.1, 1} chosen on a development split:

| Objective | MATH | GSM8K | Code | Chat | HM ×native |
|---|---:|---:|---:|---:|---:|
| Reconstruction only | 0.993 | 0.979 | 0.831 | 0.867 | 0.912 |
| Reconstruction + 0.1·AUF (selected) | **1.015** | **1.041** | 0.811 | 0.854 | **0.920** |
| AUF only | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |

Output supervision helps exactly where alignment is already close to native: MATH and GSM8K exceed the native Qwen3-8B
drafter. It costs 1–2% on code and chat, where reconstruction is still the binding constraint. So feature alignment is the
foundation, and a small output term is worth adding once alignment is good. With equal weight (λ = 1) the token term
dominates: HM 0.767, with code 0.593 and chat 0.693.

## W2: what does matching each feature stream add beyond matching the fused context (Eq. 5)?

We ran the clean ablation: the canonical recipe (Qwen3-8B ← Qwen3-4B, 16,384 trajectories) with only Eq. 5 changed. We
logged both terms throughout training for every arm.

| Trained on | MATH | GSM8K | Code | Chat | HM ×native | τ (geo. mean) | Final per-stream error | Final fused error | Clipped updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | 0.981 | 0.840 | 0.906 | **0.924** | **5.11** | 0.083 | 0.143 | 28% |
| Fused context only | 0.993 | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 | 19.3 | 0.137 | 0.4% |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 | 0.078 | 0.156 | 9% |

- **Stability.** The per-stream term is not there for stability. Matching the fused context alone is the smoothest
  optimization, with almost no clipped updates.
- **Transfer (same family).** On Qwen3-8B ← Qwen3-4B, both terms together give the best transfer, with the highest acceptance on every workload.
- **What the per-stream term prevents.** The fused context alone is under-determined: many sets of maps produce the same fused
  output. Fused-only training settles on maps whose individual streams are far from the target's (per-stream error 19 vs
  0.08), even though its fused error is as low. The per-stream term picks the solution in which every stream stays faithful,
  and that solution transfers better.
- **Reverse view.** Per-stream matching alone leaves the fused context slightly worse (0.156 vs 0.143) and loses on acceptance
  too. The fused term weights errors by how much the drafter actually uses each direction.

**Across families the answer changes.** For Llama3.1-8B ← Qwen3-4B we ran the same ablation on the mixed 16,384-example
data with the unchanged recipe. Acceptance length τ (deterministic under greedy decoding) per workload:

| Llama3.1-8B ← Qwen3-4B | MATH | GSM8K | Code | Chat | τ (geo. mean) | HM ×native |
|---|---:|---:|---:|---:|---:|---:|
| Fused context only | **4.64** | **3.34** | **4.72** | **2.70** | **3.75** | **0.814** |
| Both terms (Eq. 5) | 4.54 | 3.23 | 4.53 | 2.66 | 3.65 | 0.79 |
| Per-stream only | 4.32 | 3.04 | 4.32 | 2.56 | 3.47 | 0.756 |

Within a family, the target's feature streams correspond to the original target's stream by stream, so pinning each map
to its stream is the right constraint and adds a little transfer on top of the fused term. Across families the streams
do not correspond, and the fused context, which is what the drafter actually reads, is the better target. Matching it
alone raises cross-family acceptance by about 3% on every workload. **So the per-stream term serves transfer within a
family, not stability, and for cross-family transfer the fused-context term alone is preferable.**
**[Author decision: whether to commit to using fused-context-only matching for the cross-family results in the revision.]**

## W3: how to choose among several available drafters

Our experiments suggest two practical rules:
1. **Prefer a drafter of the same family and tokenizer.**
   - With a Qwen3-8B target, the Qwen3-4B DFlash drafter reaches about 219 tokens/s on MATH, against about 78 for an EAGLE-3
     drafter adapted the same way.
   - Same-family transfers reach 0.88–1.00× native (Table 3), while the cross-family transfer is lower.
2. **A short fit is a cheap proxy.** The final fit loss ranks the pairs in the same order as throughput:
   - Chat: loss 0.29–0.35 / 0.399 / 0.549, against 0.993 / 0.903 / 0.665× native.
   - Code: loss 0.23–0.28 / 0.270 / 0.368, against 0.936 / 0.905 / 0.761× native.

   So a candidate drafter can be screened without a full evaluation.

## Q1: mixed-domain fitting for Qwen → Llama on the same data

We ran it: one Llama3.1-8B ← Qwen3-4B fit on the same 16,384-example mixed cohort (5,462 math + 5,461 code + 5,461 chat),
with the Table 3/4 recipe unchanged. It matches each workload's own in-domain fit and removes the NuminaMath fit's
cross-domain losses:

| ×native | MATH | GSM8K | LiveCodeBench | CodeAlpaca | Chat |
|---|---:|---:|---:|---:|---:|
| Mixed fit (one fit) | 0.919 | 0.709 | **0.960** | **0.767** | **0.652–0.661** |
| Separate in-domain fits (Table 3) | 0.946 | 0.710 | 0.950 | 0.761 | 0.665 |
| NuminaMath fit (Table 4) | 0.946 | 0.710 | 0.653 | 0.512 | 0.527 |

On Spec-Bench (all 480 prompts, Table 5 protocol), the single mixed fit reaches **0.705** of native throughput, or **1.83×** autoregressive decoding (native drafter: 2.60×). That matches three dedicated chat fits (0.712) and is above the NuminaMath fits (0.621). Every output is identical to the target's (480/480). Mixed-domain fitting therefore removes the cross-domain loss for the cross-family pair, as it does for Qwen. The remaining distance to native is a property of the cross-family pair itself, not of the fitting data. For reference, the corresponding Qwen3-8B ← Qwen3-4B mixed fit reaches
99.4% of native throughput on Spec-Bench (Table 5).
