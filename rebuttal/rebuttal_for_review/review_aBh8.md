# Response to Reviewer aBh8

*Reviewer scores: Rating 2 (weak rejection), Soundness 2, Presentation 3, Informativeness 2, Confidence 3*

## Response to Reviewer aBh8, part 1 of 3: Drafter LoRA, and where the maps differ

Thank you for your insightful and thorough review, and for recognising that one frozen drafter can serve several targets and that our choice of loss is well argued. Your comments on drafter LoRA, on how the gains spread across tasks, and on the loss of the baselines led us to new experiments that have made the paper clearer and stronger.

**RelaySpec reuses one frozen drafter across model sizes and families, which drafter LoRA methods cannot do, and we show this end to end, including serving different models from one drafter in vLLM.**

We would like to highlight the core idea of RelaySpec to clarify our contribution.

**Linear transformations of features are enough to reuse a drafter across models:** RelaySpec shows that the hidden features $h_i$ of a new target can be mapped *linearly* into the features a frozen drafter was trained on, and that this keeps the drafter fast. For a DFlash drafter with frozen fusion blocks $F_i$, the drafter reads $c = \mathrm{RMSNorm}\big(\sum_{i=1}^{5} F_i W_i h_i\big)$, where only the linear maps $W_i$ are trained. A Qwen3-4B DFlash drafter reused for Qwen3-8B this way reaches 99.4% of the native drafter's throughput on Spec-Bench, and even a least squares fit with no training run reaches 0.90 of the native drafter's speed. The per stream maps are simply how we fit and deploy this linear transformation, with no extra cost at inference.

**The same method works for different models and for fine tuned versions of a model:** Across different models, a frozen drafter is reused for a larger model of the same family (Qwen3-8B with the Qwen3-4B drafter), a smaller one (Qwen3-4B with the Qwen3-8B drafter) and a model of another family (Llama-3.1-8B with the Qwen3-4B drafter), with both DFlash and EAGLE-3 drafters. For fine tuned versions, the same maps adapt the drafter to LoRA fine tunes of its own model, from math and code to KiCad, NACHA and medical text, with a 1.40× average speedup over the unadapted drafter on the paper's five LoRA targets. The drafter's weights never change, so one drafter can serve several such targets at the same time, which we have shown in vLLM for Qwen3-4B, a LoRA fine tune of it and Qwen3-8B.

We address each point below.

**W1a: Drafter LoRA as the key comparison (Appendix Table 21)**

> **Reviewer, Weakness 1:** For the contribution to be significant, the comparison that matters is against simply LoRA-tuning the drafter rather than against the unadapted drafter. A drafter LoRA can also be merged for single-target deployment, and in multi-target serving it can be swapped per request just like RelaySpec’s maps (this is what methods like S-LoRA do), so the “frozen drafter” property does not buy much on its own. The paper does run this controlled comparison, but in Appendix Table 21, which I found somewhat odd given how important it is. There, drafter LoRA comes close to the proposed maps (HM 1.418 vs. 1.445), and outside of KiCad there is no clear advantage for the maps at all.


Thank you, this point made drafter LoRA a main comparison of the paper. We have moved it into the main paper and also added two new LoRA targets, NACHA (bank payment files) and medical text, chosen by a fixed rule before any measurement.

**Table A:** *Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B. GSM8K, KiCad and NanoCoder are from Table 21, NACHA and medical are new, and the last row is the HM over all five.*

| Target | Drafter LoRA (r128, 36.7M params) | RelaySpec maps (32.8M params) |
|---|---:|---:|
| GSM8K | 1.430 | 1.436 |
| KiCad | 1.883 | 2.075 |
| NanoCoder | 1.129 | 1.113 |
| NACHA (new) | 2.383 | 2.416 |
| Medical (new) | 1.359 | 1.360 |
| HM, all five targets | 1.528 | 1.550 |

On LoRA fine tunes of the same model the difference is small (HM 1.550 against 1.528), and we do not claim a large gain here. The main difference is the cross model case, where a drafter LoRA cannot connect the new model on its own, as we show next.

**W1b: Advantage of the maps outside KiCad**

Thank you, this pushed us to show clearly where the maps differ. We agree the two are on par on LoRA fine tunes. The advantage of the maps appears when the target is a different model. A DFlash drafter reads the target's hidden states through an input of fixed width, and Qwen3-8B (width 4,096) does not fit a drafter built for Qwen3-4B (width 2,560). We tested whether a drafter LoRA can connect such a model, using a Qwen3-8B target, the Qwen3-4B DFlash drafter, the same data, and learning rates selected on a development split.

**Table B:** *Qwen3-8B target with the Qwen3-4B DFlash drafter. Throughput relative to the native drafter (harmonic mean over four workloads), by how the new target is connected.*

| How the new target is connected | Drafter LoRA | HM × native |
|---|---|---:|
| Frozen random projection | yes (r128) | 0.344 |
| Frozen identity projection (zero padded) | yes (r128) | 0.332 |
| Projection trained together with the LoRA (AUF token loss) | yes (r128) | 0.683 |
| **RelaySpec maps** | no | **0.912** |
| **RelaySpec maps, closed form least squares (no training run)** | no | **0.903** |
| **RelaySpec closed form maps + drafter LoRA** | yes (r128) | **0.983** |

A drafter LoRA alone keeps only a third of the drafter's speed. The linear feature map does the work, and a LoRA adds on top of it. So, for cross model transfer, a drafter LoRA is an addition to RelaySpec, not a replacement for it. We have added this experiment to the paper.

---

## Response to Reviewer aBh8, part 2 of 3: Serving, and gains beyond KiCad

**W1c: Per request swapping of a drafter LoRA, as in S-LoRA**

Thank you, this point led to our new experiment serving different models from one drafter, now the main serving result of the paper. For several LoRAs of one base model, we agree that both can be swapped per request, and they reach the same throughput under load. The frozen drafter buys two further things.

First, **one frozen drafter can serve different models at once**, which S-LoRA cannot, since S-LoRA swaps LoRAs of one base model. For example, a coding agent may use Qwen3-4B for easy steps, the larger Qwen3-8B for planning, and a Qwen3-4B LoRA fine tuned for code (NanoCoder) for specialized tasks, all served together from the same Qwen3-4B DFlash drafter. We ran this setting in vLLM. One frozen Qwen3-4B DFlash drafter served Qwen3-4B, Qwen3-4B + NanoCoder LoRA and Qwen3-8B at the same time (384 interleaved requests, one L40S).

**Table C:** *Total server throughput relative to autoregressive decoding when one frozen Qwen3-4B DFlash drafter serves Qwen3-4B, Qwen3-4B + NanoCoder LoRA and Qwen3-8B together in vLLM, by number of concurrent clients.*

| Concurrent clients | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Total throughput vs autoregressive | 3.83× | 3.59× | 3.39× | 2.91× | 3.34× |

At one client, each target matches its speedup when served alone (Qwen3-8B 3.6×, NanoCoder 4.6×, Qwen3-4B 3.2×). A drafter LoRA cannot serve the Qwen3-8B target at all. We have made this the main serving result of the paper and moved the multi LoRA serving experiment to the appendix.

Second, the maps are cheaper to serve. They use 8 to 17× less adapter compute per drafter step (0.26 to 0.59 ms, against 4.4 to 4.6 ms for a rank 128 LoRA), and they need no change to the serving engine.

**W2: Small gains on NanoCoder, and whether the gains depend on KiCad**

> **Reviewer, Weakness 2:** RelaySpec seems to help little in domains the drafter already handles reasonably well (e.g., NanoCoder), which is not too bad in itself and somewhat expected. But since KiCad contributes most of the average throughput gain on the LoRA targets (2.09× versus 1.09–1.41× elsewhere), I wonder whether the map approach only works well on particular tasks.


Thank you, this led us to test two new LoRA targets, which show the gains are not specific to KiCad. As you said, the small NanoCoder gain is expected. The released DFlash drafter was already trained on CodeAlpaca, so code leaves little room, and every method gains least there (Table 6, SD² 1.041×, OmniDraft 1.031×). KiCad is not a special case, either for LoRA fine tunes of the same model or across models.

**LoRA fine tunes of the same model:**

**Table D:** *RelaySpec on LoRA fine tunes of Qwen3-4B and Qwen3-8B, at temperature 0. τ is the mean acceptance length, and the speedup is over the unadapted drafter. The two new targets were chosen by a fixed rule before any measurement.*

| Base model | LoRA target | τ, unadapted drafter | τ, RelaySpec | Speedup vs unadapted drafter |
|---|---|---:|---:|---:|
| Qwen3-4B | GSM8K | 4.47 | 5.98 | 1.41× |
| Qwen3-4B | KiCad | 4.82 | 10.07 | 2.09× |
| Qwen3-4B | NanoCoder | 5.11 | 5.53 | 1.09× |
| Qwen3-8B | GSM8K | 4.76 | 6.34 | 1.36× |
| Qwen3-8B | CodeAlpaca | 5.62 | 5.63 | 1.05× |
| Qwen3-4B | **NACHA (new)** | 5.85 | **14.53** | **2.42×** |
| Qwen3-4B | **Medical (new)** | 4.80 | **6.59** | **1.36×** |

RelaySpec speeds up the drafter on every target, on two base models, and the largest gain is on the new NACHA target (2.42×), not on KiCad. We have added both new targets to the paper.

**Across models, on a broad benchmark:**

**Table E:** *RelaySpec on all 480 Spec-Bench prompts in six categories, for Qwen3-8B ← Qwen3-4B (Table 5) and Qwen3-4B ← Qwen3-8B, each with one fit on mixed data. For each pair we give the speedup over autoregressive decoding (×AR) and the throughput relative to the target's native drafter.*

| Pair | Metric | All prompts | MT-Bench | Translation | Summarization | QA | Math | RAG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | ×AR | 2.49× | 2.85× | 1.91× | 1.76× | 1.87× | 4.38× | 2.19× |
| | Relative to native | 0.994 | 0.984 | 0.976 | 1.018 | 0.985 | 0.997 | 1.008 |
| Qwen3-4B ← Qwen3-8B | ×AR | 2.46× | 2.80× | 1.81× | 1.81× | 1.88× | 4.19× | 2.28× |
| | Relative to native | 0.946 | 0.960 | 0.967 | 0.931 | 0.947 | 0.938 | 0.936 |

For both pairs, RelaySpec is 1.76× to 4.38× faster than autoregressive decoding in every category. It stays within 2.4% of the native drafter in every category for Qwen3-8B ← Qwen3-4B, and within 7% for Qwen3-4B ← Qwen3-8B. So the gains are not tied to particular tasks or to one pair. We have added both pairs to the paper.

---

## Response to Reviewer aBh8, part 3 of 3: The loss of the Table 6 baselines

**Q1: The loss used for the Table 6 baselines**

> **Reviewer, Question 1:** Were the baselines in Table 6 trained with the same loss? The ablations suggest the loss has an effect on speedup, and it seems OmniDraft is trained with a reverse-KL loss while RelaySpec uses AUF.


Thank you, this made the comparison fairer. The Table 6 baselines were trained with their own losses (forward KL for SD², reverse KL for OmniDraft), not AUF, so we have retrained them with AUF, keeping everything else unchanged (3 seeds). As you requested, this comparison is for the fine tuning case of Table 6, the LoRA fine tunes of Qwen3-4B, and Table F below gives the results.

**For a new model, SD² and OmniDraft must retrain the drafter, while RelaySpec reuses it:**
- **SD² and OmniDraft retrain the drafter itself:** on a DFlash drafter this means training about 600M parameters per target (626.6M for SD², the steering projections plus all 582M drafter weights).
- **RelaySpec trains only linear maps:** the drafter stays frozen, and only 32.8M parameters are trained for a LoRA target and 52.4M for a new model of another width, so it needs much less compute and data.
- **Thousands of trajectories instead of a new drafter:** a cross model fit uses only thousands of target trajectories, against about 800,000 examples to train a DFlash drafter from scratch.
- **DFlash speed is kept, with one drafter for every target:** the new model keeps DFlash's speed (99.4% of the native drafter on Spec-Bench for Qwen3-8B ← Qwen3-4B), and one drafter in memory serves every target.

We have added this comparison to the paper.

**Table F:** *The Table 6 baselines, the fine tuning case. Speedup over the unadapted drafter on the LoRA fine tunes of Qwen3-4B, mean over 3 seeds. Rows marked (new) are retrained with AUF. RelaySpec is measured in the same runs as the new rows.*

| Method | Loss | Trainable params | GSM8K | KiCad | NanoCoder | HM |
|---|---|---:|---:|---:|---:|---:|
| SD² (steering + drafter fine tuning) | forward KL | 626.6M | 1.293 | 1.927 | 1.041 | 1.332 |
| SD² (steering + drafter fine tuning) (new) | AUF | 626.6M | 1.389 | 1.928 | 1.117 | 1.406 |
| SD², frozen drafter | forward KL | 44.6M | 1.218 | 1.758 | 0.991 | 1.250 |
| SD², frozen drafter | AUF | 44.6M | 1.292 | 1.481 | 1.050 | 1.249 |
| OmniDraft (drafter LoRA r32) | reverse KL | 9.2M | 1.314 | 1.393 | 1.031 | 1.225 |
| OmniDraft (drafter LoRA r32) (new) | AUF | 9.2M | 1.376 | 1.752 | 1.113 | 1.366 |
| **RelaySpec (linear maps)** | AUF | 32.8M | **1.400** | **2.154** | **1.093** | **1.433** |

As you expected, the loss matters in the fine tuning case. Both baselines improve with AUF and come closer. Measured in the same runs, RelaySpec stays ahead on HM, with about 19× fewer trainable parameters than SD². We have updated the paper with these rows.

**Compatibility with DFlash:** Neither SD² nor OmniDraft was designed for DFlash, and we ported both for Table 6. SD² adds steering vectors inside the drafter but leaves the drafter's feature input unchanged, so on DFlash it works only while the target keeps the same hidden width. OmniDraft was built for a small drafter that reads tokens and no hidden states, and it bridges models through their vocabularies. That bridge does not give DFlash the hidden states it needs, so on DFlash only OmniDraft's LoRA training carries over, again for targets of the same width. RelaySpec was built for drafters that read hidden states. It works with DFlash and EAGLE-3 as they are, and its maps merge into the drafter's existing fusion projection, so the DFlash drafter runs unchanged at inference for every target, including targets of another width.

Thank you again for your time and thoughtful feedback. It has improved both the experiments and the presentation of the paper. We hope these answers address your concerns, and we are happy to clarify anything further.
