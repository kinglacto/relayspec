# Response to Reviewer 24zd

*Reviewer scores: Rating 3 (weak acceptance), Soundness 2, Presentation 3, Informativeness 2, Confidence 3*

## Response to Reviewer 24zd, part 1 of 3: The core idea, and the direct projection baseline (W1 and Q1)

Thank you for your insightful review and helpful questions, and for recognising our main finding, that a linear map between target and drafter recovers much of the speed while the drafter stays frozen. Running the comparisons you suggested has improved the paper.

We would like to highlight the core idea of RelaySpec to help clarify our contribution.

**Linear transformations of features are enough to reuse a drafter across models:** RelaySpec shows that the hidden features $h_i$ of a new target can be mapped *linearly* into the features a frozen drafter was trained on, and that this keeps the drafter fast. For a DFlash drafter with frozen fusion blocks $F_i$, the drafter reads $c = \mathrm{RMSNorm}\big(\sum_{i=1}^{5} F_i W_i h_i\big)$, where only the linear maps $W_i$ are trained. A Qwen3-4B DFlash drafter reused for Qwen3-8B this way reaches 99.4% of the native drafter's throughput on Spec-Bench, and even a least squares fit with no training run reaches 0.90 of the native drafter's speed. The per stream maps are simply how we fit and deploy this linear transformation, with no extra cost at inference.

**The same method works for different models and for fine tuned versions of a model:** Across different models, a frozen drafter is reused for a larger model of the same family (Qwen3-8B with the Qwen3-4B drafter), a smaller one (Qwen3-4B with the Qwen3-8B drafter) and a model of another family (Llama-3.1-8B with the Qwen3-4B drafter), with both DFlash and EAGLE-3 drafters. For fine tuned versions, the same maps adapt the drafter to LoRA fine tunes of its own model, from math and code to KiCad, NACHA and medical text, with a 1.40× average speedup over the unadapted drafter on the paper's five LoRA targets. The drafter's weights never change, so one drafter can serve several such targets at the same time, which we have shown in vLLM for Qwen3-4B, a LoRA fine tune of it and Qwen3-8B.

We have run every comparison requested and address each point below.

**W1 and Q1: Tuning the direct fusion projection update separately**

> **Reviewer, Weakness 1:** The ablations leave some uncertainty about what specifically makes the proposed recipe effective. Appendix I.1 includes a direct fusion-projection update, but it uses the same learning rate and update budget as the maps. Since the maps ultimately produce a modified fusion projection, a separately tuned projection baseline matters: the observed difference may depend substantially on optimization and parameterization. Likewise, Table 22 compares complete training recipes rather than varying only the objective. It supports the selected recipes, but provides less direct support for the paper’s explanation of why LoRA adaptation and cross-model transfer require different supervision. These issues do not undermine the measured speedups, but they weaken the interpretation of the ablations.

> **Reviewer, Question 1:** Parameterization comparison: Was the direct fusion-projection baseline tuned with its own learning rate? How sensitive is its gap to RelaySpec to that choice? A matched-budget comparison after separate tuning would help establish the benefit of learning per-stream maps.


**Separately tuned comparison:** Yes, the direct update now has its own tuned learning rate. Thank you, this comparison sharpened our contribution: it showed that the two forms are equivalent and that the maps' advantage is a learning rate that carries across drafters. We have tuned both methods separately on the same learning rate grid ($3\times10^{-5}$ to $3\times10^{-3}$), with selection on a development split, the same data, the same 512 updates and the same 32.8M parameters.

**Table A:** *Throughput on the test prompts relative to the unadapted drafter, for the maps and the direct update, each with its own learning rate selected on a development split. Each value is the mean of two fits on independently drawn training sets.*

| Parameterization | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update $F_i + D_i$ | 1.326 | 2.341 | 1.113 | 1.443 |

Tuned separately, the two match. We have replaced the single learning rate comparison in the paper with this tuned comparison.

**Equivalence when $F_i$ is full rank:** Training the maps $W_i$ and directly updating the fusion block $F_i$ are the same whenever $F_i$ is full rank. If $F_i$ is invertible, then

$$D_i = F_i\,(W_i - I), \qquad W_i = I + F_i^{-1} D_i$$

turn one into the other, so both describe exactly the same set of drafters with the same number of parameters. We checked every fusion block of all four drafters we use (Qwen3-4B, Qwen3-8B and Llama-3.1-8B DFlash, and Qwen3-4B EAGLE-3), and all of them are full rank. So in every case in the paper, the two ways are mathematically equivalent. We have added this equivalence to the paper.

**Choice of parameterization:** Either of the two equivalent ways can carry RelaySpec's linear transformation, and directly tuning $F$ is a viable alternative. We use the maps $W_i$ because one learning rate works for them across drafters, which makes them simpler to train on a new drafter (part 2 of this reply). We have added this discussion, with directly tuning $F$ as an alternative, to the theory and ablation parts of the paper.

**Implication for the contribution:** Our core novelty is showing that a linear transformation of the features is enough to reuse a drafter across models and on fine tuned models. Whether this linear map is stored as $W_i$ or folded into $F_i$ is a choice between equivalent forms. We have updated the contribution statement to say this.

---

## Response to Reviewer 24zd, part 2 of 3: Learning rate sensitivity, and changing only the loss (W1, Q1 and Q2)

**W1 and Q1 (continued): Sensitivity to the learning rate**

The whole gap in Table 21 came from the shared learning rate.

**Table B:** *Development acceptance length (geometric mean over GSM8K, KiCad and NanoCoder) for the maps and the direct update at each learning rate, on the Qwen3-4B DFlash drafter and on a second drafter, Qwen3-4B EAGLE-3. Only the learning rate changes. The best learning rate of each row is in bold.*

| Drafter | Method | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---|---:|---:|---:|---:|---:|
| DFlash | Maps | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| DFlash | Direct | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |
| EAGLE-3 | Maps | 5.92 | **6.16** | 6.14 | 6.03 | 5.58 |
| EAGLE-3 | Direct | 5.94 | 6.21 | **6.27** | 6.14 | 5.65 |

At the shared learning rate of Table 21 ($10^{-4}$), the direct update reaches 6.14 against 7.06. At its own best ($10^{-3}$) it reaches 7.09.

**Practical benefit of the maps:** Their best learning rate does not depend on the drafter. It is $10^{-4}$, the paper's default, on both drafters, while the direct update's best moves from $10^{-3}$ to $3\times10^{-4}$. The drafter normalizes the fused context, so the size of $F$ does not change the drafter or the gradient of the maps, but the step the direct update needs grows with the size of $F$:

$$\mathrm{RMSNorm}(s z) = \mathrm{RMSNorm}(z) \quad\Longrightarrow\quad \eta^{*}_{\text{maps}}(sF) = \eta^{*}_{\text{maps}}(F), \qquad \eta^{*}_{\text{direct}}(sF) = s\,\eta^{*}_{\text{direct}}(F)$$

EAGLE-3's fusion blocks are 6.7× smaller than DFlash's, and the direct update's fitted optimum moved by 6.1×. Multiplying $F$ by 8 confirms this: the maps keep their result at the same learning rate (7.19 → 7.16), while the direct update drops (7.11 → 6.20) until its learning rate is also multiplied by 8. So the maps can be trained on a new drafter with one learning rate, while the direct update needs a new sweep for each drafter. We have added both sweeps and the scaling test to the paper.

**W1 and Q2: Isolating the effect of the loss**

> **Reviewer, Question 2:** Objective comparison: Which training settings differ between the objective recipes in Table 22? Do you have a comparison that holds the data, initialization, and optimization schedule fixed while changing only the loss? This would help distinguish evidence for the proposed explanation from evidence that the complete recipes work well.


**Differences between the Table 22 recipes:** The recipes in Table 22 also differed in learning rate and in which positions are supervised. We have replaced them in the paper with the comparison below, which changes only the loss and keeps everything else the same.

**Comparison with only the loss changed:** Thank you, this gave direct support for our choice of loss. We have run it for target replacement (Qwen3-8B ← Qwen3-4B). It uses the same 8,192 trajectories, the same initialization and schedule, and 3,072 updates, at two learning rates.

**Table C:** *Throughput relative to the native drafter for Qwen3-8B ← Qwen3-4B when only the loss changes, at two learning rates. The fit uses NuminaMath math data, so MATH and GSM8K are in domain and Code and Chat are out of domain. HM is over the four workloads.*

**Learning rate $10^{-3}$:**

| Loss | Supervised positions | MATH | GSM8K | Code | Chat | HM |
|---|---|---:|---:|---:|---:|---:|
| Reconstruction (Eq. 5) | 25% of all | **0.993** | **0.979** | **0.831** | **0.867** | **0.912** |
| Reconstruction (Eq. 5) | same 32 as AUF | 0.959 | 0.938 | 0.769 | 0.827 | 0.866 |
| AUF | 32 positions | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |
| Decaying CE | 32 positions | 0.929 | 0.971 | 0.508 | 0.692 | 0.725 |

**Learning rate $10^{-4}$:**

| Loss | Supervised positions | MATH | GSM8K | Code | Chat | HM |
|---|---|---:|---:|---:|---:|---:|
| Reconstruction (Eq. 5) | 25% of all | **0.978** | **0.920** | **0.631** | **0.715** | **0.785** |
| Reconstruction (Eq. 5) | same 32 as AUF | 0.944 | 0.829 | 0.522 | 0.644 | 0.697 |
| AUF | 32 positions | 0.891 | 0.866 | 0.387 | 0.552 | 0.599 |
| Decaying CE | 32 positions | 0.879 | 0.904 | 0.409 | 0.551 | 0.615 |

**Key observations:**
- **Reconstruction is best overall at both learning rates,** even when it uses exactly the same 32 positions as AUF.
- **The token losses do well only on math,** the data the maps were fitted on. On code and chat they fall well behind (AUF 0.485 and 0.681, against 0.769 and 0.827 for reconstruction).
- **A likely explanation, based on these results:** a new target model writes much the same text as the old one, but its hidden features are different. Reconstruction learns to translate those features, and this works on any topic. A token loss only learns to predict the fitting text, so it does not carry over to other topics.
- **The LoRA case is the opposite:** by the same reasoning, a LoRA fine tune keeps nearly the same features but writes different text, so there the maps need a token loss (AUF).

---

## Response to Reviewer 24zd, part 3 of 3: Independent evaluation (W2 and Q3)

**W2 and Q3: Independent evaluation of the transfer results**

> **Reviewer, Weakness 2:** The independent validation of transfer is narrower than I would like. Near-native performance is most convincing for same-family transfers; for Llama-3.1-8B, Table 3 reports only 66.5% of native-drafter throughput on chat, although other workloads fare considerably better. Appendix A.2 also states that the evaluation prompts in Tables 3 and 4 were used during method development. The fresh-prompt check is helpful, but covers only one transfer direction and two workloads. This leaves uncertainty about whether the broader transfer results hold beyond the settings used to develop the method.

> **Reviewer, Question 3:** Independent evaluation: Which method or hyperparameter choices were made using the evaluation prompts in Tables 3 and 4? Is fresh-prompt evaluation available for the reverse same-family transfer or the cross-family setting? Those results would materially affect my confidence in the generality of the transfer claims.


**On new prompts never used anywhere, with the recipe fixed in advance, the transfer results hold in all three directions and on every workload. 11 of the 12 fresh results match the paper's value within 0.02 or exceed it, so they do not depend on the prompts used in development. The one exception, Llama chat, is explained below.**

**Design choices made on the prompts of Tables 3 and 4:** Only for Qwen3-8B ← Qwen3-4B were recipe settings (training set size, position coverage and the loss for transfer) checked on that pair's prompts, as Appendix A.2 discloses. The map design was chosen on 128 separate held out NuminaMath problems. Every other pair and every LoRA target reuses the recipe with no new selection. We have added this list to the paper.

**Fresh prompt evaluation in all three directions:** Thank you, this extended our independent check from one direction to all three. We built new test sets of 128 prompts each (MATH, LiveCodeBench, CodeAlpaca, Chat) that were never used for anything, and evaluated with the recipe fixed in advance. For the reverse pair we trained one new fit on mixed math, code and chat data.

**Table D:** *Every fresh result, by domain. Throughput relative to the native drafter. Each of the paper's fits was evaluated on the fresh test sets of its own domain. For the reverse pair we trained one new mixed fit that covers every domain.*

| Pair and fit | Fresh MATH | Fresh LiveCodeBench | Fresh CodeAlpaca | Fresh Chat |
|---|---:|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B, the paper's fits | 1.003 to 1.007 (A.2) | 0.956 | 0.947 | 1.006 |
| Llama3.1-8B ← Qwen3-4B, the paper's fits | 0.964 | 0.941 | 0.793 | 0.606 |
| Qwen3-4B ← Qwen3-8B, one mixed fit (new) | 0.974 | 0.876 | 0.895 | 0.956 |

We have added these results to the paper.

**Cross family transfer and Llama chat (66.5%):**
- **Hardest pair:** Llama is a different model family with a different tokenizer.
- **Fresh chat result (0.606):** The fits' own Chat source (UltraFeedback's ShareGPT subset) has no unused prompts left, so the untouched Chat cohort comes from UltraFeedback's UltraChat subset, a different prompt source from the Chat fits' training data. The native Llama3.1-8B drafter is known to have been trained on UltraChat and thus keeps its acceptance length there, while the mapped drafter's drops.
- **Not caused by the fitting data:** a new fit on mixed math, code and chat data reaches 0.652 on chat, the same as the chat only fit, and matches the code fits (LiveCodeBench 0.960, CodeAlpaca 0.767).
- **Still faster than autoregressive decoding:** in every Spec-Bench category, for all three pairs (Table E).

**Table E:** *One fit on mixed data per pair, on all 480 Spec-Bench prompts. For each pair, the first row is the speedup over autoregressive decoding (×AR) and the second is the throughput relative to that pair's native drafter.*

| Pair | Metric | All | MT-Bench | Translation | Summarization | QA | Math | RAG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | ×AR | 2.49× | 2.85× | 1.91× | 1.76× | 1.87× | 4.38× | 2.19× |
| | Relative to native | 0.994 | 0.984 | 0.976 | 1.018 | 0.985 | 0.997 | 1.008 |
| Qwen3-4B ← Qwen3-8B | ×AR | 2.46× | 2.80× | 1.81× | 1.81× | 1.88× | 4.19× | 2.28× |
| | Relative to native | 0.946 | 0.960 | 0.967 | 0.931 | 0.947 | 0.938 | 0.936 |
| Llama3.1-8B ← Qwen3-4B | ×AR | 1.83× | 2.12× | 1.50× | 1.59× | 1.78× | 2.18× | 1.83× |
| | Relative to native | 0.705 | 0.746 | 0.740 | 0.648 | 0.722 | 0.706 | 0.671 |

All three mixed fits use the same 16,384 training prompts as the paper's mixed fit (5,462 NuminaMath math, 5,461 CodeAlpaca code and 5,461 UltraFeedback chat prompts), chosen by a fixed rule and checked to share no prompt with any evaluation set, including Spec-Bench and the fresh test sets. We have added these mixed fits to the paper.

Thank you again for your time and thoughtful feedback. It has improved both the experiments and the presentation of the paper. We hope these answers address your concerns, and we are happy to clarify anything further.
