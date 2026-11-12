## General Response to All Reviewers

We thank all reviewers for their thoughtful reviews and the new experiments their questions led to.

**Our contribution and the strengths the reviewers noted**

- **A linear transformation of a model's hidden features is enough to reuse a frozen drafter across model sizes, families and fine tunes.** Reviewer 24zd called this finding the paper's "strongest contribution", and Reviewer 1TGT saw drafter reuse as "a meaningful way to reduce training and maintenance costs".

- **The reviewers found our experimental study comprehensive and convincing.** Reviewer UbxB noted that it is "more substantial than the simplicity of the method might suggest", and Reviewer 24zd that it "goes beyond an isolated improvement over an unadapted baseline", spanning two drafter families, comparisons with adaptation baselines and alternative components, and concurrent serving. Reviewer aBh8 found our choice of loss "well argued and backed by ablation".

**What the new experiments show**

- **The new experiments confirm our claims and address the reviewers' main concerns.**
  - The transfer results hold on fresh prompts and with mixed fitting data in all three directions.
  - RelaySpec gains on two new LoRA targets and stays on par with or ahead of the baselines under the same loss.
  - One frozen drafter serves models of different sizes at the same time, which drafter LoRA methods cannot do.
  - The loss-only ablations confirm which loss works best in each setting.
  - Training the fusion $F_i$ directly and training maps $W_i$ in front of it are equivalent, since every fusion block has full rank, and both perform the same when tuned.

**New results added to the paper**

1. **The maps and a direct update of the fusion are equivalent, and this is an important addition to the paper.**
   - Reviewers UbxB and 24zd pointed us to this equivalence and suggested that we tune the direct update separately.
   - Every fusion block of our drafters has full rank, so either form can be turned into the other.
   - When each form is tuned with its own learning rate, the two perform the same (HM 1.440 vs 1.443).
   - The direct update is also a linear map of the features, so we have added it to the paper as a valid and equivalent form of RelaySpec, with the rank analysis and the tuned comparison. We are grateful to the reviewers for this contribution.
2. **Drafter LoRA and drafter adaptation methods such as SD² and OmniDraft cannot reuse a feature-conditioned drafter such as DFlash for a model of a different size or family, because the new model's hidden width does not match the drafter's input.**
   - We thank Reviewer aBh8 for suggesting the drafter LoRA comparison and the same-loss baselines, both of which we have added to the paper.
   - For example, a Qwen3-4B drafter expects 2,560-dimensional features, while Qwen3-8B produces 4,096-dimensional ones, so these methods need the full drafter retrained for each new model (582M parameters, against 52.4M for our maps).
   - Adding a drafter LoRA on top of the maps gives the best results, with more trained parameters (89.1M against 52.4M).
   - On fine tunes of the same model, where these methods apply, we retrained SD² and OmniDraft with our loss (AUF). RelaySpec stays on par with or slightly ahead of them (HM 1.433 vs 1.406 and 1.366).
3. **One frozen drafter serves models of different sizes and their fine tunes at the same time.**
   - We thank Reviewer aBh8 for raising multi-target serving, and this is now the main serving result in the paper.
   - In vLLM, one Qwen3-4B DFlash drafter served interleaved requests for Qwen3-4B, a LoRA fine tune of it and Qwen3-8B, each through its own target's maps.
   - Total throughput was 2.91× to 3.83× that of autoregressive decoding, from 1 to 32 clients.
4. **The transfer results hold on fresh prompts and with mixed fitting data.**
   - We thank Reviewers UbxB, 24zd and 1TGT for raising this concern, and we have added both checks to the paper.
   - On prompts never used during development, all but one result in the three directions match the original prompts within 0.02 or exceed them.
   - A single fit on mixed data per model pair stays close to the in-domain fits on the original prompts, and reaches 0.994, 0.946 and 0.705 of the native drafter on Spec-Bench.
5. **RelaySpec also gains on two new LoRA targets.**
   - We thank Reviewer aBh8 for asking whether our gains depend on KiCad, and we have added both targets to the paper.
   - On two targets chosen in advance by a fixed rule, RelaySpec speeds up the unadapted drafter by 2.42× on bank payment files (NACHA) and by 1.36× on medical answers.
6. **Feature reconstruction works best for a new model, and the output loss works best for a fine tune.**
   - We thank Reviewers 24zd and 1TGT for asking for loss-only ablations, and we have added these ablations to the paper.
   - In the loss ablations, reconstruction is clearly faster when the target model is replaced (HM 0.912 vs 0.710, with only the loss changed), while the output loss (AUF) is faster for LoRA fine tunes (HM 1.376 vs 1.052).