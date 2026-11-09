# Response to Reviewer 1TGT

*Reviewer scores: Rating 3 (weak acceptance), Soundness 3, Presentation 3, Informativeness 2, Confidence 2*

We thank the reviewer for the positive and thoughtful review, for recognizing that reusing a drafter is a meaningful way to reduce training and maintenance costs, that changing only the feature interface recovers substantial performance, and for the insightful questions which led to new experiments that strengthened the paper.

## Weakness 1

> **Reviewer, Weakness 1:** This paper uses feature reconstruction when replacing the target model, but the replacement may change output preferences and hidden features. When is feature alignment sufficient to maintain good acceptance, and when would direct supervision on the output of new targets also be needed?


Based on our empirical results: **Feature alignment is the foundation when the target is replaced; output supervision is needed when the target is fine-tuned.** 

A replaced target computes different features.
Reconstruction maps them back into the space the drafter was trained on, and on same-family pairs the drafter's
proposals are then accepted almost as often as the native drafter's (Table 3). 

A LoRA-fine-tuned target keeps nearly the
same features but was trained to change its continuations, which no feature mapping can recover and thus output
supervision is needed. The paper's objective comparison (Table 22) shows this split. For target replacement the fit uses
NuminaMath (math) data, so MATH and GSM8K are in domain and Code and Chat are out of domain.

All evaluations in this reply use greedy decoding (temperature 0), and every paper value is taken from the temperature-0 rows of Tables 3/4.

| Setting | Workload | Metric | Feature reconstruction | Output supervision (AUF) |
|---|---|---|---:|---:|
| LoRA fine-tuning (3 Qwen3-4B targets, each fit on its own data) | HM over GSM8K, KiCad, NanoCoder | Throughput × unadapted drafter | 1.052 | **1.376** |
| Target replacement (Qwen3-8B ← Qwen3-4B, NuminaMath fit) | MATH (in domain) | Throughput × native drafter | **0.998** | 0.884 |
| | GSM8K (in domain) | Throughput × native drafter | **0.990** | 0.911 |
| | Code (out of domain) | Throughput × native drafter | **0.828** | 0.385 |
| | Chat (out of domain) | Throughput × native drafter | **0.891** | 0.558 |

Reconstruction leads in domain and keeps working outside its fitting domain, where output supervision collapses.

**Combining reconstruction and output supervision** On Qwen3-8B ← Qwen3-4B we trained reconstruction + λ·AUF jointly on one NuminaMath fit, with the
same data, initialization, positions and schedule, and λ ∈ {0.1, 1} selected on a development
split. The first and last rows also show that the split holds when only the loss changes. Throughput relative to the
native drafter:

| Objective | MATH | GSM8K | Code | Chat | HM | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction only | 0.993 | 0.979 | **0.831** | **0.867** | 0.912 | 5.05 |
| Reconstruction + 0.1·AUF (selected) | **1.015** | **1.041** | 0.811 | 0.854 | **0.920** | **5.13** |
| Reconstruction + 1·AUF | 0.988 | 0.932 | 0.593 | 0.693 | 0.767 | 4.48 |
| AUF only | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 | 4.13 |

With λ = 0.1, a small output term raises acceptance length in domain (MATH and GSM8K) over reconstruction alone; while large output weight hurts everywhere. For target replacement, feature alignment is therefore the foundation,
and adding a downweighted AUF supervision term at best matches target reconstruction in terms of throughput (~0.8% difference in speedup). 

## Weakness 2

> **Reviewer, Weakness 2:** Since the drafter receives only the fused features, what additional benefit does matching each feature stream provide beyond matching the fused context? Is this mainly intended for stable training or to improve transfer performance? (Equation (5))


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

> **Reviewer, Weakness 3:** RelaySpec assumes access to a pretrained drafter for a related model. When several drafters are available, what should guide the choice for a new target? Is a drafter trained for the same model family a reasonable default, or does selecting a suitable drafter require adapting and evaluating each candidate?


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

> **Reviewer, Question 1:** Has a mixed domain fitting evaluation been conducted on the Qwen-to-Llama transfer at the same data? Does it substantially reduce the gap in Table 4?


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
