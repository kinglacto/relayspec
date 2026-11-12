Thank you for the thorough review, and for recognising that one frozen drafter can serve several targets and that our choice of loss is well argued.

Our core finding, summarized in the general response, is that a linear transformation of features is enough to reuse a frozen drafter across model sizes and families.

## Weakness 1

- **Our main contribution is a method that works across model sizes, families and fine tunes, and shows that a linear transformation between features suffices. Drafter LoRA methods cannot do this on their own:** a drafter LoRA cannot read the hidden states of a different model (e.g. Qwen3-4B drafter, width 2,560 → Qwen3-8B, width 4,096).
- **The best cross-model results come from using RelaySpec maps and a drafter LoRA together, each trained with its own loss (0.983 of the native speed, Table A):** the maps are set first with our reconstruction loss and then frozen, and the drafter LoRA is then trained on top of them with AUF.
- **To find which part contributes more, we ablated each one, and most of the gain comes from the RelaySpec maps themselves:** the maps alone, with the drafter left unchanged, reach 0.903 to 0.912, while a drafter LoRA behind a random projection reaches only 0.344. Our reconstruction loss also matters: the same maps trained with AUF reach 0.710. Adding the drafter LoRA on top of the maps raises the result from 0.903 to 0.983.
- **Thank you for leading us to this enhancement, which combines RelaySpec maps with a drafter LoRA:** since it is built on the RelaySpec linear maps, we see this combination as a variant of RelaySpec. With about 1.7 times the parameters of the maps alone (52.4M for the maps plus 36.7M for the drafter LoRA), the combination gives higher throughput, while the linear maps remain the part that makes drafter reuse across models possible. We have added this variant and the ablation to the paper.

**Table A. Qwen3-4B DFlash drafter reused for a Qwen3-8B target.** Throughput relative to the native Qwen3-8B drafter, per workload and as the HM over the four. Every row is fitted on the same 8,192 NuminaMath trajectories, so MATH and GSM8K are in domain and Code and Chat are out of domain. Every projection and map has the same shape (2,560 × 4,096 per stream). The maps are set with our reconstruction loss unless marked AUF, and the drafter LoRA (r128) is trained with AUF.

| What is in front of the frozen fusion | Drafter LoRA | Trained params | MATH (in domain) | GSM8K (in domain) | Code (out of domain) | Chat (out of domain) | HM × native |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Drafter LoRA without RelaySpec maps** | | | | | | | |
| Random projection, frozen | trained with AUF | 36.7M | 0.411 | 0.431 | 0.232 | 0.391 | 0.344 |
| Projection (Xavier init) trained jointly with the LoRA | trained with AUF | 89.1M | 0.919 | 0.967 | 0.466 | 0.679 | 0.696 |
| **RelaySpec maps only** | | | | | | | |
| RelaySpec maps trained with AUF | none | 52.4M | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |
| RelaySpec maps, closed form | none | 52.4M | 0.965 | 0.946 | 0.824 | 0.892 | 0.903 |
| **RelaySpec maps, gradient descent** | **none** | **52.4M** | **0.993** | **0.979** | **0.831** | **0.867** | **0.912** |
| **Both: RelaySpec maps + drafter LoRA (variant of RelaySpec)** | | | | | | | |
| **RelaySpec maps, closed form + drafter LoRA** | **trained with AUF** | **89.1M** | **1.039** | **1.101** | **0.872** | **0.950** | **0.983** |

- **RelaySpec maps come second both in domain and out of domain, the first being frozen RelaySpec maps with drafter LoRA** (trained with AUF while the maps are trained with the paper's reconstruction loss and frozen during LoRA training). Adding the drafter LoRA makes it about 8% faster across all four workloads and in domain, but it trains 70% more parameters. Most of the gains come from the maps alone. When a projection (Xavier init) and the drafter LoRA are trained jointly with AUF, the result is about 24% slower than RelaySpec maps alone, despite 70% more trainable parameters.
- **On fine tunes of the same model, the two are on par (Table B):** we have moved this comparison into the main paper and added two targets chosen by a fixed rule, NACHA (bank payment files) and medical text.
- **Outside KiCad the two are also on par, and we do not claim a gain on fine tunes of the same model:** the advantage of the maps is the cross-model case and serving different models from one drafter.
- **For a single fine tune of the same model, both can be merged, so deployment costs the same:** our maps fold into the fusion projection, and a drafter LoRA folds into the drafter's weights.

**Table B.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B.

| Method | GSM8K | KiCad | NanoCoder | NACHA (new) | Medical (new) | HM |
|---|---:|---:|---:|---:|---:|---:|
| Drafter LoRA (r128, 36.7M params) | 1.430 | 1.883 | 1.129 | 2.383 | 1.359 | 1.528 |
| RelaySpec maps (32.8M params) | 1.436 | **2.075** | 1.113 | **2.416** | 1.360 | **1.550** |

**Serving several targets: RelaySpec handles fine tunes and different models, while S-LoRA and other methods cannot handle models of different sizes**

- **One frozen drafter can serve models of different sizes at the same time, which S-LoRA and other methods cannot do:** they swap LoRAs of one base model, while our maps connect the same frozen drafter to fine tunes of Qwen3-4B and to Qwen3-8B. RelaySpec handles both fine tunes and different models.
- **In vLLM, this runs 2.91× to 3.83× faster than autoregressive decoding:** one Qwen3-4B DFlash drafter served Qwen3-4B, its NanoCoder LoRA and Qwen3-8B together, at 1 to 32 clients. We have made this the main serving result and moved multi LoRA serving to the appendix.

## Weakness 2

- We thank the reviewer for raising this, which led us to test RelaySpec on two new domains and strengthened our results. **Our gains are not limited to KiCad, and the largest gain is on the new NACHA target:** over all seven LoRA targets the speedup is 1.05× to 2.42× (Table C). Among the two new targets, **NACHA (bank payment files)** reaches **2.42×**, the largest gain, and **medical (doctor answers to patient questions)** reaches **1.36×**.

- **The small NanoCoder gain is expected, because the drafter was already trained on code:** the released DFlash drafter was trained on CodeAlpaca, so it already drafts code well, and every method gains least there (Table E).
- **Across models, every task category gains:** one mixed fit per model pair is 1.50× to 4.38× faster than autoregressive decoding in every Spec-Bench category (Table D). We have added both new targets and these pairs to the paper.

**Table C.** RelaySpec on all seven LoRA targets. $\tau$ is the mean acceptance length, and the speedup is over the unadapted drafter (wall clock time).

| Base model | LoRA target | $\tau$, unadapted drafter | $\tau$, RelaySpec | Speedup |
|---|---:|---:|---:|---:|
| Qwen3-4B | GSM8K (math) | 4.47 | 5.98 | 1.41× |
| Qwen3-4B | KiCad (circuit schematics) | 4.82 | 10.07 | 2.09× |
| Qwen3-4B | NanoCoder (code) | 5.11 | 5.53 | 1.09× |
| Qwen3-4B | **NACHA, bank payment files (new)** | 5.85 | **14.53** | **2.42×** |
| Qwen3-4B | **Medical, doctor answers (new)** | 4.80 | **6.59** | **1.36×** |
| Qwen3-8B | GSM8K (math) | 4.76 | 6.34 | 1.36× |
| Qwen3-8B | CodeAlpaca (code) | 5.62 | 5.63 | 1.05× |

**Table D.** One mixed fit per model pair on all 480 Spec-Bench prompts.

| Pair | ×AR, all prompts | ×AR, range over six categories | Relative to native drafter |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 2.49× | 1.76× to 4.38× | 0.994 |
| Qwen3-4B ← Qwen3-8B | 2.46× | 1.81× to 4.19× | 0.946 |
| Llama3.1-8B ← Qwen3-4B | 1.83× | 1.50× to 2.18× | 0.705 |

## Question 1

- **The baselines previously used their own losses. We have now retrained them with the same loss (AUF), and RelaySpec still stays on par or slightly ahead, with 19× fewer parameters than SD²:** we used AUF over 3 seeds and kept everything else unchanged. RelaySpec is ahead on KiCad, on par on GSM8K and slightly behind on NanoCoder (HM 1.433 vs 1.406 and 1.366, Table E).
- **The biggest advantage over SD² and OmniDraft is the cross-model case: for a different model across sizes (e.g. Qwen3-4B → Qwen3-8B), neither applies, because of the same width mismatch:** SD² leaves the drafter's input layer unchanged, so it still expects the old width, and OmniDraft bridges models through their vocabularies, which does not give DFlash the hidden states it needs. **The only option is to retrain the full drafter for each new model (582M parameters), against 52.4M parameters of our maps.**

**Table E.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B, mean $\pm$ standard deviation over 3 seeds. Rows marked (new) use AUF.

| Method | Loss | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|---:|---:|
| SD² (steering + drafter fine tuning) | forward KL | 626.6M | 1.293 ±.018 | 1.927 ±.029 | 1.041 ±.029 | 1.332 ±.011 |
| SD² (steering + drafter fine tuning) (new) | AUF | 626.6M | 1.389 ±.007 | 1.928 ±.079 | **1.117** ±.020 | 1.406 ±.012 |
| SD², frozen drafter | forward KL | 44.6M | 1.218 ±.018 | 1.758 ±.047 | 0.991 ±.027 | 1.250 ±.026 |
| SD², frozen drafter (new) | AUF | 44.6M | 1.292 ±.014 | 1.481 ±.007 | 1.050 ±.006 | 1.249 ±.008 |
| OmniDraft (drafter LoRA r32) | reverse KL | 9.2M | 1.314 ±.035 | 1.393 ±.015 | 1.031 ±.020 | 1.225 ±.020 |
| OmniDraft (drafter LoRA r32) (new) | AUF | 9.2M | 1.376 ±.023 | 1.752 ±.077 | 1.113 ±.040 | 1.366 ±.031 |
| **RelaySpec (linear maps)** | AUF | 32.8M | **1.400** ±.014 | **2.154** ±.106 | 1.093 ±.017 | **1.433** ±.023 |

- **The loss matters for the baselines:** with AUF, SD² with drafter fine tuning and OmniDraft come closer, while SD² with a frozen drafter does not gain.
- **All new numbers come from the same runs:** RelaySpec was refitted and timed with the new rows (1.433, against 1.406 in the original runs). We have updated the paper with these rows.

We hope these answers address your concerns, and we are happy to clarify anything further.
