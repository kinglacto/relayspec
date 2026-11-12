We thank the reviewer for the positive and thoughtful review, for recognizing that changing only the feature interface recovers substantial performance, and for the insightful questions which led to new experiments that strengthened the paper.

## **Weakness 1**

Based on empirical results, we find that **feature reconstruction is sufficient when a same-family target replaces the original and output supervision is needed when the target is fine-tuned.**

A replaced target computes different features and the reconstruction loss maps them back into the space that the drafter was trained on; so the drafter predicts tokens similar to how it did with its original target. On same-family pairs this reaches near-native throughput since next-token predictions align at most positions. Because it matches features rather than outputs, its gains hold out of domain as well.

A LoRA-fine-tuned target was trained to change its token predictions, which no feature mapping can recover and thus output supervision is needed.

A direct comparison of the two losses below illustrates this.
All evaluations in this reply use greedy decoding.

For LoRA targets, AUF is 31% faster than reconstruction loss (Table A).

**Table A.** LoRA targets: throughput relative to the unadapted drafter.

| Setting | Workload | Feature reconstruction | Output supervision (AUF) |
|---|---|---:|---:|
| LoRA fine-tuning | HM over GSM8K, KiCad, NanoCoder | 1.052 | **1.376** |


For cross-model targets (Qwen3-8B ← Qwen3-4B, NuminaMath fit), only the loss changed (trained on 8,192 trajectories). Position coverage is a characteristic of each loss, not a control to be held fixed. Reconstruction supervises features at 25% of positions, while AUF supervises 32 anchors per sequence, each of which represents a full drafted block of 16 tokens (up to 15 of which receive a loss: the accepted prefix and the first wrong token).

**Table B.** Qwen3-8B ← Qwen3-4B, only the loss changed: throughput relative to the native drafter.

| Loss | Supervised per sequence | MATH (in domain) | GSM8K (in domain) | Code (out of domain) | Chat (out of domain) | Training time |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction (25% of positions) | ≈ 330 tokens (feature matched) | **0.993** | **0.979** | **0.831** | **0.867** | **15 min** |
| AUF (32 anchors) | up to 480 tokens (32 blocks × 15 tokens) | 0.937 | 0.963 | 0.485 | 0.681 | 30 min |

With only the loss changed (Table B), reconstruction beats AUF in-domain and stays far ahead out of domain even though AUF received twice the training compute.

We have replaced the cross-transfer rows of the objective comparison (Table 28 in Appendix I.2) with this loss-only comparison and Section 4.8 summarizes it.

---

## **Weakness 2**

We thank the reviewer for this question which led to strengthening the justification of the objective term and overall soundness of the paper.

We found that **matching each feature stream is mainly for transfer performance, not stability.** Fused-context loss is already stable; adding the per-stream term gave a small acceptance length gain that is larger than the seed-to-seed noise and also serves as a regularizer that keeps the map weights and the fused vector's norm before RMSNorm from growing.

We ran an ablation on Qwen3-8B ← Qwen3-4B (Table C).

**Table C.** Eq. 5 ablation (3 seeds, 16,384 NuminaMath trajectories, evaluated on a separate held-out set): acceptance length (τ) and throughput relative to the native drafter, mean ± standard deviation over seeds.

| Trained on | MATH τ | GSM8K τ | Code τ | Chat τ | τ (geo. mean) | HM × native |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | **7.491 ± 0.010** | 6.270 ± 0.011 | **4.991 ± 0.039** | **2.691 ± 0.013** | **5.011 ± 0.013** | **0.935 ± 0.002** |
| Fused context only | 7.434 ± 0.010 | 6.260 ± 0.021 | 4.916 ± 0.036 | 2.643 ± 0.003 | 4.959 ± 0.014 | 0.922 ± 0.002 |
| Per-stream only | 7.425 ± 0.005 | **6.293 ± 0.011** | 4.899 ± 0.008 | 2.677 ± 0.006 | 4.975 ± 0.002 | 0.920 ± 0.006 |

The gain of combining both terms is several times the seed-to-seed standard deviation of the other two objectives; so empirically both-terms loss was the best.

**Stability:** fused-only and both-terms trained smoothly while per-stream showed frequent loss spikes (Table D). Its error is divided by the norm of the original target's hidden state which likely makes it spiky when that norm is tiny. In combined training, the fused term makes up most of the loss and the gradient varied far less. (A spike is an update whose loss exceeds twice the median of the previous 100 updates.)

**Table D.** Training stability, mean over 3 seeds.

| Trained on | Loss spikes per run | Gradient-norm variability (in second half of training) |
|---|---:|---:|
| Fused context only | 0.3 | 0.24 |
| Both terms (Eq. 5) | 2.7 | 0.70 |
| Per-stream only | 55.7 | 1.67 |

**The per-stream term acts as a regularizer.** RMSNorm normalizes the scale of the fused vector so the fused term is oblivious to its scale. With the fused term alone, nothing stops the maps from learning updates that increase the scale of the learned W matrix values (~3.75x) and thus the scale of the projections Wh; in fact, the fused vector before RMSNorm became ~5x without the per-stream term (Table E).

**Table E.** Scale of the maps and of the fused vector (fused-vector norm: median over held-out tokens).

| Trained on | Map weights $\lVert W_i\rVert_F$ ÷ least-squares maps (closed form solution) | Fused-vector norm ÷ original (Both pre-RMSNorm) |
|---|---:|---:|
| Per-stream only | 0.80 | 0.98 |
| Both terms (Eq. 5) | 0.86 | 0.97 |
| Fused context only | 3.75 | 4.9 |

We have added this three-seed ablation of Eq. 5 to Appendix I.5 (Table 33), with the stability and map-scale measurements in Table 34.

---

## **Weakness 3**

We thank the reviewer for this practical question that strengthened the paper's deployability. 

**Yes, a same-family drafter is a reasonable default, the strongest available drafter architecture should be preferred, and candidates can be screened without adapting each one.**

1. **Same family first.** Transfer within a family reaches near-native throughput but across families it is lower (Table F).

**Table F.** In-domain fits from paper Table 3: throughput relative to the native drafter.

| Pair | Family | CodeAlpaca | Chat | MATH | GSM8K | HM |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | same | 0.936 | 0.993 | 0.999 | 0.985 | **0.978** |
| Qwen3-4B ← Qwen3-8B | same | 0.905 | 0.903 | 0.965 | 0.960 | **0.932** |
| Llama3.1-8B ← Qwen3-4B | different | 0.761 | 0.665 | 0.946 | 0.710 | 0.757 |

2. **Prefer the strongest drafter architecture available.** On the Qwen3-8B target (MATH), transferred DFlash and EAGLE-3 drafters both matched their native drafters' throughput (0.999× and 1.08× native). So DFlash, which is ~3× faster natively (219.8 vs 72.2 tokens/s), stays ~3× faster after transfer.

3. **Screen candidates with a closed-form fit.** Fitting the per-stream term of Eq. 5 with closed-form least squares, we find that context error of the resulting maps is a good indicator of transfer quality. With one target (Llama3.2-3B) and dataset (NuminaMath)/recipe held fixed, it identified the best of three candidate drafters by a wide margin. Two candidates with nearly the same error also performed within 5% of each other with the smaller drafter displaying a slight edge (Table G).

**Table G.** Drafter screening on Llama3.2-3B (new fits, all evaluated in one session).

| Source drafter | Context error of the least-squares maps | Throughput × AR (HM) | τ (mean) |
|---|---:|---:|---:|
| Llama-3.1-8B DFlash (same family) | **0.193** | **2.258** | **3.833** |
| Qwen3-4B DFlash | 0.295 | 1.696 | 3.094 |
| Qwen3-8B DFlash | 0.290 | 1.624 | 2.993 |

We have added this guidance and the drafter-screening experiment to Appendix G.

---

## **Question 1**

We thank the reviewer for suggesting this experiment; it showed that a single mixed fit closes most of the Table 4 gap.

**Yes, and yes.** We fitted Llama3.1-8B ← Qwen3-4B on the mixed data of the Table 5 protocol. A mixed fit has the same size and number of updates as a per-workload fit, with a third of the
data from each domain to match compute and training time. 

On the original Tables 3/4 prompts, the single mixed fit removes most of the Table 4 gap of the NuminaMath fit and stays close to the in-domain fits (Table H).

**Table H.** Llama3.1-8B ← Qwen3-4B, original Tables 3/4 prompts: throughput relative to the native drafter.

| Workload | NuminaMath fit | In-domain fit | One mixed fit |
|---|---:|---:|---:|
| MATH | **0.946** | **0.946** (NuminaMath) | 0.919 |
| GSM8K | **0.710** | **0.710** (NuminaMath) | 0.709 |
| LiveCodeBench | 0.653 | 0.950 (CodeAlpaca) | **0.960** |
| CodeAlpaca | 0.512 | 0.761 (CodeAlpaca) | **0.767** |
| Chat | 0.527 | **0.665** (UltraFeedback) | 0.652 |

**Table I.** All 480 Spec-Bench prompts (Table 5 protocol): throughput relative to the native drafter.

| Pair | Math fit | Chat fit | One mixed fit |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 0.946 | **0.998** | 0.994 |
| Llama3.1-8B ← Qwen3-4B | 0.621 | **0.712** | 0.705 |

The mixed fit is within a point of the best single-domain fit on Spec-Bench (Table I).

We have added the mixed fits to Appendix C.3; the Qwen3-8B ← Qwen3-4B mixed fit is in Table 5 (Section 4.2).

We hope these answers address your concerns. We are happy to clarify anything further.