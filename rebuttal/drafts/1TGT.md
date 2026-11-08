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
  behaviour cannot be recovered by alignment alone. We test whether adding output supervision helps:
  **[E5: joint reconstruction + AUF on Qwen3-8B ← Qwen3-4B and Llama3.1-8B ← Qwen3-4B: …]**. An earlier sequential variant
  (reconstruction followed by AUF) improved GSM8K (1.045 vs 0.942 ×native) but reduced code and chat, so the combination needs
  care.

## W2: what does matching each feature stream add beyond matching the fused context (Eq. 5)?

In our experience the per-stream term does most of the work:
- A closed-form solve with only the per-stream term keeps 97.0–99.6% of the throughput of the full iterative fit across
  Qwen3-8B ← Qwen3-4B, Qwen3-4B ← Qwen3-8B and Llama3.1-8B ← Qwen3-4B.
- An earlier fit with only the fused-context term (a replacement fusion matrix) gave 1.015× native, against 1.025× with both
  terms.

The per-stream term pins each map to a well-defined target, the original stream, which makes the problem well posed and stable.
The fused-context term then weights errors by how much the drafter actually uses each direction. We ran the clean ablation with
an identical recipe: **[E6: per-stream only / fused only / both, Qwen3-8B ← Qwen3-4B and Llama3.1-8B ← Qwen3-4B]**.

## W3: how to choose among several available drafters

Our experiments suggest two practical rules:
1. **Prefer a drafter of the same family and tokenizer.**
   - With a Qwen3-8B target, the Qwen3-4B DFlash drafter reaches about 219 tokens/s on MATH, against about 78 for an EAGLE-3
     drafter adapted the same way.
   - Same-family transfers reach 0.88–1.00× native (Table 3), while the cross-family transfer is lower.
2. **A short fit is a cheap proxy.** The final fit loss ranks the pairs in the same order as throughput:
   - Chat: loss 0.29–0.35 / 0.399 / 0.549, against 0.993 / 0.903 / 0.665× native.
   - Code: loss 0.23–0.28 / 0.270 / 0.368, against 0.936 / 0.905 / 0.761× native.

   So a candidate drafter can be screened without a full evaluation. **[E7: two source drafters adapted to the same target
   (Llama3.2-3B from Qwen3-4B vs Llama3.1-8B), and whether a 10% fit predicts the final ranking …]**

## Q1: mixed-domain fitting for Qwen → Llama on the same data

**[E3: a T4 fit on the same 16,384-example mixed cohort used for the Spec-Bench fit (5,462 math + 5,461 code + 5,461 chat),
evaluated on all Table 3/4 cells and Spec-Bench: …]** For reference, the corresponding Qwen3-8B ← Qwen3-4B mixed fit reaches
99.4% of native throughput on Spec-Bench (Table 5).
