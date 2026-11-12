## General Response to All Reviewers

We thank all reviewers for their thoughtful reviews and for recognising the practical value of reusing one frozen drafter. Their questions led to several new experiments.

**What the new experiments show**

- **The new experiments confirm our claims and address the reviewers' main concerns.** The transfer results hold on fresh prompts and with mixed fitting data in all three directions. RelaySpec gains on two new LoRA targets and stays on par with or ahead of SD² and OmniDraft when all use the same loss. One frozen drafter serves models of different sizes at the same time, which drafter LoRA methods cannot do. The loss-only ablations confirm which loss works best in each setting. Finally, our maps are equivalent to a direct update of the fusion, which we have added as an equivalent form of RelaySpec.

**Our contribution**

- **A linear transformation of a model's hidden features is enough to reuse a frozen drafter across model sizes, families and fine tunes.** This transformation can be applied as maps $W_i$ in front of the drafter's frozen fusion $F_i$. It can also be applied as an equivalent direct update of $F_i$. We chose the maps. A Qwen3-4B DFlash drafter reused for Qwen3-8B reaches 99.4% of the native drafter's throughput on Spec-Bench.

**New results added to the paper**

1. **The maps and a direct update of the fusion are equivalent, and this is an important addition to the paper.**
   - Reviewers UbxB and 24zd pointed us to this equivalence and suggested that we tune the direct update separately.
   - Every fusion block of our drafters has full rank, so either form can be turned into the other.
   - When each form is tuned with its own learning rate, the two perform the same (HM 1.440 vs 1.443).
   - The direct update is also a linear map of the features, so we have added it to the paper as a valid and equivalent form of RelaySpec.
   - We have also added the equivalence, the rank analysis and the tuned comparison to the paper, and we are grateful to the reviewers for this contribution.
2. **Drafter LoRA and drafter adaptation methods such as SD² and OmniDraft cannot directly handle a model of a different size or family, because its hidden width does not match the drafter's input.**
   - We thank Reviewer aBh8 for suggesting the drafter LoRA comparison and the same-loss baselines, both of which we have added to the paper.
   - For example, a Qwen3-4B drafter expects 2,560-dimensional features, while Qwen3-8B produces 4,096-dimensional ones, so these methods need the full drafter retrained for each new model (582M parameters, against 52.4M for our maps).
   - Adding both a drafter LoRA and the RelaySpec maps gives the best results, at the cost of more trained parameters (89.1M against 52.4M for the maps alone).
   - On fine tunes of the same model, where these methods apply, we retrained SD² (with and without drafter fine tuning) and OmniDraft (a drafter LoRA) with our loss (AUF). RelaySpec stays on par with or slightly ahead of them (HM 1.433 vs 1.406 and 1.366), while training 19× fewer parameters than SD².
3. **One frozen drafter serves models of different sizes and their fine tunes at the same time.**
   - We thank Reviewer aBh8 for raising multi-target serving, and this is now the main serving result in the paper.
   - **Setup:** in vLLM, one Qwen3-4B DFlash drafter served interleaved requests for Qwen3-4B, a LoRA fine tune of it and Qwen3-8B, each through its own target's maps.
   - **Result:** total throughput was 2.91× to 3.83× that of autoregressive decoding, from 1 to 32 clients.
   - **What this shows:** one drafter can serve models of different sizes at the same time, while multi-LoRA serving such as S-LoRA only swaps adapters of one base model.
4. **The transfer results hold on fresh prompts and with mixed fitting data.**
   - We thank Reviewers UbxB, 24zd and 1TGT for raising this concern, and we have added both checks to the paper.
   - On prompts never used during development, all but one result in the three directions match the original prompts within 0.02 or exceed them.
   - A single fit on mixed data per model pair stays close to the in-domain fits (0.994, 0.946 and 0.705 of the native drafter on Spec-Bench).
5. **RelaySpec also gains on two new LoRA targets.**
   - We thank Reviewer aBh8 for asking whether our gains depend on KiCad, and we have added both targets to the paper.
   - On two targets chosen in advance by a fixed rule, RelaySpec speeds up the unadapted drafter by 2.42× on bank payment files (NACHA) and by 1.36× on medical answers.
6. **Feature reconstruction works best for a new model, and the output loss works best for a fine tune.**
   - We thank Reviewers 24zd and 1TGT for asking for loss-only ablations, and we have added these ablations to the paper.
   - With everything else fixed, reconstruction is clearly faster when the target model is replaced (HM 0.912 vs 0.710), while the output loss (AUF) is faster for LoRA fine tunes (HM 1.376 vs 1.052).