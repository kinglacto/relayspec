Thank you for the thorough review, for recognising that one frozen drafter can serve several targets and that our choice of loss is well argued.

## **Weakness 1**

- **Our main contribution is a method that works across model sizes, families and fine tunes. We show that a linear transformation between features suffices. Drafter LoRA cannot do this for targets with a different hidden dimension:** (e.g. Qwen3-4B drafter, width 2,560 → Qwen3-8B, width 4,096). Behind a random frozen projection it keeps only 0.344 of the native speed and 0.696 when the projection is trained jointly with it (AUF loss) against 0.912 for RelaySpec maps alone (Table A).

- **The two combine well:** maps fitted in closed form (per stream term of Eq. 5) and then frozen, with a drafter LoRA trained on top with AUF, reaches 0.983 (0.973 with gradient-descent learned maps instead): about 8% faster than maps alone but costs 70% more parameters. Since it is built on maps, we see this as a variant of RelaySpec. Most of the gains, however, come from the maps alone. When a projection (Xavier initialization) and the drafter LoRA are jointly trained with AUF, the result is about 24% slower than RelaySpec maps alone despite the same 70% increase in parameter count.

- Thank you for leading us to this; we have added it to Section 4.7 (Table 7) and its ablations to Appendix K.

**Table A. Qwen3-8B ← Qwen3-4B DFlash.** Every row is fitted on the same 8,192 NuminaMath trajectories, so MATH and GSM8K are in domain and Code and Chat are out of domain. The maps are trained with our reconstruction loss (closed form: its per-stream term by least squares; gradient descent: both terms) unless marked AUF. The drafter LoRA (r128) is trained with AUF. Throughput relative to native drafter:

| What is in front of the frozen fusion | Drafter LoRA | Trained params | MATH (in domain) | GSM8K (in domain) | Code (out of domain) | Chat (out of domain) | HM × native |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Drafter LoRA without RelaySpec maps** | | | | | | | |
| Random projection, frozen | trained with AUF | 36.7M | 0.411 | 0.431 | 0.232 | 0.391 | 0.344 |
| Projection (Xavier init) trained jointly with the LoRA (AUF) | trained with AUF | 89.1M | 0.919 | 0.967 | 0.466 | 0.679 | 0.696 |
| **RelaySpec maps only** | | | | | | | |
| RelaySpec maps trained with AUF | none | 52.4M | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |
| RelaySpec maps, closed form | none | 52.4M | 0.965 | 0.946 | 0.824 | 0.892 | 0.903 |
| **RelaySpec maps, gradient descent** | **none** | **52.4M** | **0.993** | **0.979** | **0.831** | **0.867** | **0.912** |
| **Both: RelaySpec maps + drafter LoRA (variant of RelaySpec)** | | | | | | | |
| **RelaySpec maps, closed form + drafter LoRA** | **trained with AUF** | **89.1M** | **1.039** | **1.101** | **0.872** | **0.950** | **0.983** |
| RelaySpec maps, gradient descent + drafter LoRA | trained with AUF | 89.1M | 1.037 | 1.097 | 0.871 | 0.920 | 0.973 |

- **On fine tunes of the same model the two are on par (Table B), and we claim no gain there:** both merge into the drafter for single-target deployment and the maps' advantage is the cross-model case and serving different models from one drafter. We have summarized this comparison in Section 4.7 and added the full table to Appendix K.

**Table B.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B. All tuned to their optimal learning rate.

| Method | GSM8K | KiCad | NanoCoder | NACHA (new) | Medical (new) | HM |
|---|---:|---:|---:|---:|---:|---:|
| Drafter LoRA (rank 128, 36.7M params) | 1.369 | 2.326 | 1.097 | 2.383 | 1.359 | 1.549 |
| RelaySpec maps (32.8M params) | 1.386 | 2.191 | 1.105 | 2.416 | 1.360 | 1.547 |

**Serving several targets: RelaySpec handles LoRA targets and target models of different hidden dimension, which drafter LoRA, SD² and OmniDraft cannot.** Multi-LoRA serving such as S-LoRA only swaps adapters of one base model, not different target models.

- **In vLLM** one Qwen3-4B DFlash drafter served Qwen3-4B, its NanoCoder LoRA and Qwen3-8B together 2.91× to 3.83× faster than autoregressive decoding at 1 to 32 clients. We have added this multi-target serving result to Section 4.10 (Figure 4) with the numbers in Appendix E.1.


---

## **Weakness 2**

- We thank the reviewer for raising this concern. It led us to test RelaySpec on two new unseen LoRAs: bank payment files (NACHA) and medical Q&A (ChatDoctor), fitted with the paper's recipe unchanged. **The gains are not limited to KiCad:** over all seven LoRA targets the speedup is 1.05× to 2.42× (Table C), and the largest is on the new NACHA target.

- **The small gains on code are expected because the drafter was already trained for it:** the released DFlash drafters were trained on CodeAlpaca so it already drafts code well and every method gains least on NanoCoder and CodeAlpaca (Tables C and E).

- **Across models, every Spec-Bench category gains:** one mixed fit per pair is 1.50× to 4.38× faster than autoregressive decoding in every category (Table D). We have added both new targets to Section 4.2 and Appendix B.1 and these Spec-Bench results to Appendix C.3.

**Table C.** RelaySpec on all seven LoRA targets: speedup over the unadapted drafter (wall clock time).

| Base model | LoRA target | Speedup |
|---|---:|---:|
| Qwen3-4B | GSM8K (math) | 1.41× |
| Qwen3-4B | KiCad (circuit schematics) | 2.09× |
| Qwen3-4B | NanoCoder (code) | 1.09× |
| Qwen3-4B | **Bank payment files, NACHA (new)** | **2.42×** |
| Qwen3-4B | **Medical Q&A, ChatDoctor (new)** | **1.36×** |
| Qwen3-8B | GSM8K (math) | 1.36× |
| Qwen3-8B | CodeAlpaca (code) | 1.05× |

**Table D.** One mixed fit per model pair on all 480 Spec-Bench prompts.

| Pair | ×AR, all prompts | ×AR, range over six categories | Relative to native drafter |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 2.49× | 1.76× to 4.38× | 0.994 |
| Qwen3-4B ← Qwen3-8B | 2.46× | 1.81× to 4.19× | 0.946 |
| Llama3.1-8B ← Qwen3-4B | 1.83× | 1.50× to 2.18× | 0.705 |


---

## **Question 1**

- **The baselines previously used their own losses. We have now retrained them with the same loss (AUF) and RelaySpec still stays on par or slightly ahead with 19× fewer parameters than SD²:** We used AUF over 3 seeds and kept everything else unchanged. RelaySpec is ahead on KiCad, on par on GSM8K and marginally behind on NanoCoder (Table E).

- **The biggest advantage over SD² and OmniDraft is the cross-model case. For a different model with a different hidden dimension, neither applies to a DFlash drafter:** SD² leaves the drafter's input layer unchanged so it still expects the old width, and OmniDraft bridges models through their vocabularies which does not give DFlash the hidden states it needs. **The only option is to retrain the full drafter for each new model (582M parameters), against 52.4M parameters (for the Qwen3-8B ← Qwen3-4B pair) of our maps.**

**Table E.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B, mean $\pm$ standard deviation over 3 seeds.

| Method | Loss | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|---:|---:|
| SD² (steering + drafter fine tuning) | forward KL | 626.6M | 1.293 ±.018 | 1.927 ±.029 | 1.041 ±.029 | 1.332 ±.011 |
| SD² (steering + drafter fine tuning) (new) | AUF | 626.6M | 1.389 ±.007 | 1.928 ±.079 | **1.117** ±.020 | 1.406 ±.012 |
| SD², frozen drafter | forward KL | 44.6M | 1.218 ±.018 | 1.758 ±.047 | 0.991 ±.027 | 1.250 ±.026 |
| SD², frozen drafter | AUF | 44.6M | 1.292 ±.014 | 1.481 ±.007 | 1.050 ±.006 | 1.249 ±.008 |
| OmniDraft (drafter LoRA r32) | reverse KL | 9.2M | 1.314 ±.035 | 1.393 ±.015 | 1.031 ±.020 | 1.225 ±.020 |
| OmniDraft (drafter LoRA r32) (new) | AUF | 9.2M | 1.376 ±.023 | 1.752 ±.077 | 1.113 ±.040 | 1.366 ±.031 |
| **RelaySpec (linear maps)** | AUF | 32.8M | **1.400** ±.014 | **2.154** ±.106 | 1.093 ±.017 | **1.433** ±.023 |

- **The loss matters for the baselines:** with AUF, SD² with drafter fine tuning and OmniDraft come closer, while SD² with a frozen drafter does not gain.
- **The rows marked (new) and RelaySpec were refitted and timed together in new runs**, so they are directly comparable. The original-loss rows are from Table 6 of the paper. We have added the AUF rows to Table 6 (Section 4.6, details in Appendix A.1).

We hope these answers address your concerns. We are happy to clarify anything further.
