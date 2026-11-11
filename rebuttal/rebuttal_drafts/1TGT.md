We thank the reviewer for the positive and thoughtful review, for recognizing that reusing a drafter is a meaningful way to reduce training and maintenance costs, that changing only the feature interface recovers substantial performance, and for the insightful questions which led to new experiments that strengthened the paper.

## Weakness 1

**Feature alignment suffices when the new target makes nearly the same next-token predictions as the original (a replaced model of the same family); output supervision is needed when the target's outputs themselves have changed (a fine-tuned target).**

A drafted token is rejected when the drafter and the new target disagree. Let $d(\cdot,\cdot)$ be the probability that two next-token predictors disagree (total variation under sampling, top-token mismatch under greedy decoding). By the triangle inequality,

$$d(p,\,q_{\hat c}) \;\le\; \underbrace{d(p,\,p^{o})}_{\text{output gap}} \;+\; \underbrace{d(p^{o},\,q_{c^{o}})}_{\text{native error}} \;+\; \underbrace{d(q_{c^{o}},\,q_{\hat c})}_{\text{interface gap}}$$

where $p$ and $p^{o}$ are the new and original targets, and $q_{c^{o}}$ and $q_{\hat c}$ are the drafter reading the original and the mapped features. No map can change the native error. Reconstruction reduces the interface gap, which the paper bounds by the context error of Eq. 5 (Appendix G, Proposition 1); only training on the new target's own tokens reduces the output gap.

- **Replaced target: the interface gap dominates.** The new model's features differ (here even in width), so the drafter cannot read them without a map. Its outputs stay close to the original's: the mapped drafter, which still imitates the original target, reaches native throughput in domain. Reconstruction restores the drafter's inputs regardless of what the text is about, so it keeps working outside the fitting domain, where output supervision collapses.
- **Fine-tuned target: the output gap dominates.** A LoRA is trained to change the outputs, while its features remain readable (the unadapted drafter still drafts usefully, Table 2). Even perfect reconstruction leaves the drafter predicting the base model's outputs; only output supervision reduces this gap.

Greedy decoding; paper values from the temperature-0 rows (Table 22):

| Setting | Workload | Metric | Reconstruction | Output supervision (AUF) |
|---|---|---|---:|---:|
| Fine-tuned (3 Qwen3-4B LoRA targets) | HM over GSM8K, KiCad, NanoCoder | × unadapted drafter | 1.052 | **1.376** |
| Replaced (Qwen3-8B ← Qwen3-4B, math fit) | MATH (in domain) | × native drafter | **0.998** | 0.884 |
| | GSM8K (in domain) | × native drafter | **0.990** | 0.911 |
| | Code (out of domain) | × native drafter | **0.828** | 0.385 |
| | Chat (out of domain) | × native drafter | **0.891** | 0.558 |

**Both gaps at once (ablation; the paper's recipe is unchanged).** A small AUF term on top of reconstruction helps slightly in domain and costs slightly out of domain; a large one hurts everywhere:

| Objective (Qwen3-8B ← Qwen3-4B) | MATH | GSM8K | Code | Chat |
|---|---:|---:|---:|---:|
| Reconstruction | 0.993 | 0.979 | 0.831 | 0.867 |
| + 0.1·AUF | 1.015 | 1.041 | 0.811 | 0.854 |
| + 1·AUF | 0.988 | 0.932 | 0.593 | 0.693 |

## Weakness 2

**It mainly determines which maps are learned; transfer performance is matched.** We ran an ablation with Qwen3-8B ← Qwen3-4B, changing only Eq. 5, and logged both terms throughout training. Throughput relative to the native drafter
and acceptance length (τ):

| Trained on | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | **0.981** | **0.840** | **0.906** | **0.924** | **5.11** |
| Fused context only | **0.993** | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 |

| Trained on | Final per-stream error | Final fused-context error |
|---|---:|---:|
| Both terms (Eq. 5) | 0.083 | 0.143 |
| Fused context only | 19.3 | 0.137 |
| Per-stream only | 0.078 | 0.156 |

- **Transfer is matched.** The three objectives reach nearly the same throughput and acceptance length and with both loss
  terms τ is marginally the highest on every workload.
- **What the per-stream term adds.** The fused context alone is under-determined: many sets of maps can produce the same
  fused output, so fused-only training settles on maps whose individual streams are far from the original target's. The per-stream term selects the solution in which every stream stays faithful to the original
  target.

We will report this ablation in the revision.

## Weakness 3

**A same-family drafter is a reasonable default, and candidates can be screened without training.**

1. **Same family first.** Transfer within a family reaches near-native throughput; across families it is lower
   (Table 3, same-dataset fits):

| Pair | Family | CodeAlpaca × native | Chat × native |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | same | 0.936 | 0.993 |
| Qwen3-4B ← Qwen3-8B | same | 0.905 | 0.903 |
| Llama3.1-8B ← Qwen3-4B | different | 0.761 | 0.665 |

2. **Prefer the strongest drafter architecture available.** RelaySpec keeps a transferred drafter close to that
   drafter's native quality, so the choice of architecture carries over. For the Qwen3-8B target on MATH:

| Drafter adapted from Qwen3-4B | Native drafter for Qwen3-8B (tokens/s) | RelaySpec × native |
|---|---:|---:|
| DFlash | 219.8 | 0.999 |
| EAGLE-3 | 72.2 | 1.08 |

3. **Screen candidates with a closed-form fit.** The feature term of Eq. 5 is a per-stream least-squares problem, so a
   candidate drafter can be fitted in closed form, without any training run. Its context error predicts transfer
   quality across pairs and datasets (Pearson −0.91, Spearman −0.83; paper appendix):

| Pair | Dataset | Closed-form context error | × native |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | CodeAlpaca | 0.167 | 0.936 |
| Qwen3-8B ← Qwen3-4B | Chat | 0.197 | 0.993 |
| Qwen3-4B ← Qwen3-8B | CodeAlpaca | 0.192 | 0.905 |
| Qwen3-4B ← Qwen3-8B | Chat | 0.231 | 0.903 |
| Llama3.1-8B ← Qwen3-4B | CodeAlpaca | 0.257 | 0.761 |
| Llama3.1-8B ← Qwen3-4B | Chat | 0.302 | 0.665 |

Selecting a drafter therefore does not require adapting and evaluating every candidate: a closed-form fit ranks them.

## Question 1

We thank the reviewer for suggesting this experiment; it showed that a single mixed fit closes most of the Table 4 gap.

**Yes, and yes.** We fitted Llama3.1-8B ← Qwen3-4B on exactly the mixed data of the Table 5 fit,
with the recipe unchanged. A mixed fit has the same size and number of updates as a per-workload fit, with a third of the
data from each domain.

On the original Tables 3/4 prompts, the single mixed fit removes most of the Table 4 gap of the NuminaMath fit and stays
close to the in-domain fits:

| Llama3.1-8B ← Qwen3-4B, original prompts | NuminaMath fit | In-domain fit | One mixed fit |
|---|---:|---:|---:|
| MATH | **0.946** | **0.946** (NuminaMath) | 0.919 |
| GSM8K | **0.710** | **0.710** (NuminaMath) | 0.709 |
| LiveCodeBench | 0.653 | 0.950 (CodeAlpaca) | **0.960** |
| CodeAlpaca | 0.512 | 0.761 (CodeAlpaca) | **0.767** |
| Chat | 0.527 | **0.671** (UltraFeedback) | 0.661 |

On all 480 Spec-Bench prompts (Table 5 protocol), throughput relative to the native drafter:

| Pair | Math fit | Chat fit | One mixed fit |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 0.946 | **0.998** | 0.994 |
| Llama3.1-8B ← Qwen3-4B | 0.621 | **0.713** | 0.705 |

The mixed fit closes most of the cross-domain gap of Table 4 and is within a point of the best single-domain fit on
Spec-Bench.
