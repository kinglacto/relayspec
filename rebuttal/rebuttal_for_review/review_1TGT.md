# Response to Reviewer 1TGT

*Reviewer scores: Rating 3 (weak acceptance), Soundness 3, Presentation 3, Informativeness 2, Confidence 2*

We thank the reviewer for the positive and thoughtful review, for recognizing that changing only the feature interface recovers substantial performance, and for the insightful questions which led to new experiments that strengthened the paper.

## Weakness 1

> **Reviewer, Weakness 1:** This paper uses feature reconstruction when replacing the target model, but the replacement may change output preferences and hidden features. When is feature alignment sufficient to maintain good acceptance, and when would direct supervision on the output of new targets also be needed?


Based on our empirical results we find that **feature reconstruction is sufficient when a same-family target replaces the original; output supervision is needed when the target is fine-tuned.**

A replaced target computes different features and reconstruction maps them back into the space that the drafter was trained on, so the drafter predicts tokens similar to how it did with its original target. On same-family pairs this reaches near-native throughput since next-token predictions align at most positions. Because it matches features rather than outputs, its gains hold out of domain as well.

A LoRA-fine-tuned target was trained to change its token predictions, which no feature mapping can recover and thus output
supervision is needed.

A direct comparison of the two losses below illustrates this.
All evaluations in this reply use greedy decoding (temperature 0).

For LoRA targets, AUF is 31% faster than reconstruction loss. Throughput relative to the unadapted drafter.

| Setting | Workload | Feature reconstruction | Output supervision (AUF) |
|---|---|---:|---:|
| LoRA fine-tuning | HM over GSM8K, KiCad, NanoCoder | 1.052 | **1.376** |


For cross-model targets (Qwen3-8B ← Qwen3-4B, NuminaMath fit), only the loss changed (trained on 8,192 trajectories). Position coverage is a characteristic of each loss, not a setting to be held fixed. Reconstruction supervises features at 25% of positions, while AUF supervises 32 anchors per sequence, each of which represents a full drafted block of 16 tokens (of which, 15 tokens receive a loss). AUF therefore received twice the training compute. Throughput relative to the native drafter:

| Loss | Supervised per sequence | MATH (in domain) | GSM8K (in domain) | Code (out of domain) | Chat (out of domain) | Training time |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction (25% of positions) | ≈ 330 tokens (feature matched) | **0.993** | **0.979** | **0.831** | **0.867** | **15 min** |
| AUF (32 anchors) | 480 tokens (32 blocks × 15) | 0.937 | 0.963 | 0.485 | 0.681 | 30 min |

With only the loss changed, reconstruction beats AUF in domain and stays far ahead out of domain, even though AUF received twice the training compute.

## Weakness 2

> **Reviewer, Weakness 2:** Since the drafter receives only the fused features, what additional benefit does matching each feature stream provide beyond matching the fused context? Is this mainly intended for stable training or to improve transfer performance? (Equation (5))


We thank the reviewer for this question which led to strengthening the justification of the objective term and overall soundness of the paper.

We found that **matching each feature stream is mainly for transfer performance, not stability.** Fused-context-only loss is already stable; adding the per-stream term gave a small acceptance gain that is larger than the seed-to-seed noise and also serves as a regulariser to prevent the per-stream vector's norm from increasing. 

We ran an ablation on Qwen3-8B ← Qwen3-4B with the canonical recipe, changing only Eq. 5, and trained with three seeds. Acceptance length (τ) and throughput relative to native drafter (greedy decoding); values are mean ± standard deviation over seeds:

| Trained on | MATH τ | GSM8K τ | Code τ | Chat τ | τ (geo. mean) | HM × native |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | **7.491 ± 0.010** | 6.270 ± 0.011 | **4.991 ± 0.039** | **2.691 ± 0.013** | **5.011 ± 0.013** | **0.935 ± 0.002** |
| Fused context only | 7.434 ± 0.010 | 6.260 ± 0.021 | 4.916 ± 0.036 | 2.643 ± 0.003 | 4.959 ± 0.014 | 0.922 ± 0.002 |
| Per-stream only | 7.425 ± 0.005 | **6.293 ± 0.011** | 4.899 ± 0.008 | 2.677 ± 0.006 | 4.975 ± 0.002 | 0.920 ± 0.006 |

The gain of combining both terms is several times the seed-to-seed standard deviation of the other two objectives; so empirically both-terms loss was the best.

**Stability:** fused-only and combined training were both smooth under the tested recipe while per-stream-only showed frequent loss spikes. Its error is divided by the norm of the original target's hidden state which likely makes it spiky when that norm is tiny. In combined training, the  fused term makes up most of the loss and the gradient varied far less. (A spike is an update whose loss exceeds twice the median of the previous 100 updates.)

Mean over 3 seeds:

| Trained on | Loss spikes per run | Gradient-norm variability (in second half of training) |
|---|---:|---:|
| Fused context only | 0.3 | 0.24 |
| Both terms (Eq. 5) | 2.7 | 0.70 |
| Per-stream only | 55.7 | 1.67 |

**The per-stream term acts as a regularizer.** RMSNorm normalises the scale of the fused vector so the fused term does not see its scale. With the fused term alone, nothing stops the maps from learning updates that increase the scale of the learned projections; in fact, the per-stream outputs and the fused context vector became ~5x without the per-stream term.

Norm of the fused vector before RMSNorm, relative to the original target's for the same token (median over held-out tokens):

| Trained on | Fused-vector norm ÷ original |
|---|---:|
| Per-stream only | 0.98 |
| Both terms (Eq. 5) | 0.97 |
| Fused context only | 4.9 |

## Weakness 3

> **Reviewer, Weakness 3:** RelaySpec assumes access to a pretrained drafter for a related model. When several drafters are available, what should guide the choice for a new target? Is a drafter trained for the same model family a reasonable default, or does selecting a suitable drafter require adapting and evaluating each candidate?


We thank the reviewer for this practical question that strengthened the paper's deployability. 

**Yes, a same-family drafter is a reasonable default, the strongest available drafter architecture should be preferred, and candidates can be screened without adapting each one.**

1. **Same family first.** Transfer within a family reaches near-native throughput but across families it is lower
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

3. **Screen candidates with a closed-form fit.** Fitting the per-stream term of Eq. 5 with closed-form least squares, we find that context error of the resulting maps is a good indicator of transfer quality. With one target (Llama-3.2-3B) and dataset (NuminaMath)/recipe held fixed, it identified the best of three candidate drafters by a wide margin. Two candidates with nearly the same error also performed within 5% of each other with the smaller drafter displaying a slight edge:

| Source drafter | Context error of the least-squares maps | Throughput × AR (HM) | τ (mean) |
|---|---:|---:|---:|
| Llama-3.1-8B DFlash (same family) | **0.193** | **2.258** | **3.833** |
| Qwen3-4B DFlash | 0.295 | 1.696 | 3.094 |
| Qwen3-8B DFlash | 0.290 | 1.624 | 2.993 |

## Question 1

> **Reviewer, Question 1:** Has a mixed domain fitting evaluation been conducted on the Qwen-to-Llama transfer at the same data? Does it substantially reduce the gap in Table 4?


We thank the reviewer for suggesting this experiment; it showed that a single mixed fit closes most of the Table 4 gap.

**Yes, and yes.** We fitted Llama3.1-8B ← Qwen3-4B on the mixed data of the Table 5 protocol. A mixed fit has the same size and number of updates as a per-workload fit, with a third of the
data from each domain to match compute and training time. 

On the original Tables 3/4 prompts, the single mixed fit removes most of the Table 4 gap of the NuminaMath fit and stays
close to the in-domain fits:

| Llama3.1-8B ← Qwen3-4B, original prompts | NuminaMath fit | In-domain fit | One mixed fit |
|---|---:|---:|---:|
| MATH | **0.946** | **0.946** (NuminaMath) | 0.919 |
| GSM8K | **0.710** | **0.710** (NuminaMath) | 0.709 |
| LiveCodeBench | 0.653 | 0.950 (CodeAlpaca) | **0.960** |
| CodeAlpaca | 0.512 | 0.761 (CodeAlpaca) | **0.767** |
| Chat | 0.527 | **0.665** (UltraFeedback) | 0.652 |

On all 480 Spec-Bench prompts (Table 5 protocol), throughput relative to the native drafter:

| Pair | Math fit | Chat fit | One mixed fit |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 0.946 | **0.998** | 0.994 |
| Llama3.1-8B ← Qwen3-4B | 0.621 | **0.713** | 0.705 |

The mixed fit is within a point of the best single-domain fit on
Spec-Bench.
