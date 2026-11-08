Official Review of Submission57326 by Reviewer UbxB
Official Reviewby Reviewer UbxB25 Oct 2026, 06:39 (modified: 06 Nov 2026, 18:09)EveryoneRevisions
Paper Summary:

This paper studies how to reuse a feature-conditioned speculative drafter when its target model is LoRA-adapted or replaced. RelaySpec freezes both the target and the pretrained drafter, and learns a linear map for each incoming target-feature stream. The maps are folded into the drafter’s existing fusion projection before inference. The training objective depends on the setting: accept-until-fail token supervision for LoRA targets, and reconstruction of the original target’s features and fused context for cross-model transfer. With DFlash, the reported greedy-decoding gains over an unadapted drafter range from 1.05× to 2.09× across five LoRA workloads (Table 2). For Qwen3-8B ← Qwen3-4B, in-domain fitting recovers 93.6–99.9% of native-drafter throughput under greedy decoding (Table 3). The paper also evaluates EAGLE-3, competing adaptation methods, and multi-LoRA serving.
Presentation: 3: Clear and easy to follow.
Informativeness: 2: I learned something interesting or useful.
Soundness: 2: I have minor or fixable concerns about the paper’s soundness.
Critical Strengths:

The main contribution is a practically useful adaptation interface. Learning upstream of the frozen fusion blocks permits the maps to be merged exactly into the inference projection (Eqs. 1–2), without inserting an additional operation into every decoding step. This matters particularly for serving multiple LoRA variants with one drafter: Fig. 4 reports 1.77× aggregate throughput over the unadapted-drafter setup at 32 concurrent clients.

The empirical study is more substantial than the simplicity of the method might suggest. It covers greedy and sampled decoding, different target widths, an EAGLE-3 extension, and comparisons with SD2 and OmniDraft. In the fresh-prompt comparison (Table 6), RelaySpec achieves a harmonic-mean gain of 1.406 versus 1.332 for SD2, while training 32.8M rather than 626.6M parameters. These are meaningful efficiency gains.
Critical Weaknesses:

First, the benefit of the specific map parameterization is not yet isolated from optimization effects. For the same-width Qwen3-4B LoRA setting, each learned product is F_i W_i, where both factors are square. If F_i has full rank, this has the same function class as directly updating the corresponding fusion block. Yet Table 21 reports +107.5% for per-stream maps versus +36.7% for a direct fusion-projection update on KiCad. The two variants share a learning rate and schedule, but their optimization geometry is different. Without tuning the direct-update control or characterizing F_i, this ablation does not establish that feature-space mapping, rather than parameterization-induced preconditioning, explains the gap.

Second, the strongest cross-model claims need more independent evaluation. Appendix A.2 explicitly states that the evaluation prompts in Tables 3–4 were used during method development. The fresh-prompt check is reassuring, but it covers only MATH and Chat for Qwen3-8B ← Qwen3-4B; it does not independently test code or the reverse/cross-family transfers. The limitation matters because transfer is sensitive to the fitting domain: for example, a NuminaMath fit achieves 0.777× native throughput on CodeAlpaca for that pair (Table 4), while cross-family transfer can fall substantially further below native. Thus, the near-native result is well supported for matched fitting conditions, but less so as a general claim about transfer.
Questions For Authors:

    In Table 21, how sensitive is the direct fusion-projection baseline to its learning rate or optimizer settings? Can you report a tuned comparison and, ideally, the ranks or conditioning of the frozen F_i blocks? This would clarify what advantage is specific to learning W_i.

    Can you provide a fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance? It would also help to specify which method-design choices were informed by the prompts used in Tables 3–4. These results would materially affect my confidence in the transfer claims.

Flag For Ethics Review: No
Rating: 3: Weak acceptance
Confidence: 3: I am familiar with this topic and its relevant literature.
Official Review of Submission57326 by Reviewer 1TGT
Official Reviewby Reviewer 1TGT24 Oct 2026, 22:13 (modified: 06 Nov 2026, 18:09)EveryoneRevisions
Paper Summary:

This paper investigates how to reuse a pretrained drafter when the target model is fine-tuned or replaced. Specifically, the RelaxSpec proposed by the author learns one linear map per target feature stream while keeping the drafter's Transformer backbone frozen. These maps are merged into existing input projections for inference. Moreover, the authors use token supervision for LoRA-fine-tuned targets and feature reconstruction for cross-model transfer, and evaluate the method in multiple models, workloads, and service settings.
Presentation: 3: Clear and easy to follow.
Informativeness: 2: I learned something interesting or useful.
Soundness: 3: I have no substantive concerns about the paper’s soundness.
Critical Strengths:

    Reusing an existing drafter after updating the target model is a meaningful way to reduce training and maintenanc costs. This paper provides evidence that changing the feature interface alone can recover substantial performance without updating the drafter backbone.

    The linear maps can be absorbed into existing fusion projections, avoiding a separate mapping operation during inference.

Critical Weaknesses:

    This paper uses feature reconstruction when replacing the target model, but the replacement may change output preferences and hidden features. When is feature alignment sufficient to maintain good acceptance, and when would direct supervision on the output of new targets also be needed?

    Since the drafter receives only the fused features, what additional benefit does matching each feature stream provide beyond matching the fused context? Is this mainly intended for stable training or to improve transfer performance? (Equation (5))

    RelaySpec assumes access to a pretrained drafter for a related model. When several drafters are available, what should guide the choice for a new target? Is a drafter trained for the same model family a reasonable default, or does selecting a suitable drafter require adapting and evaluating each candidate?

Questions For Authors:

Has a mixed domain fitting evaluation been conducted on the Qwen-to-Llama transfer at the same data? Does it substantially reduce the gap in Table 4?
Flag For Ethics Review: No
Details Of Ethics Concerns:

N/A
Rating: 3: Weak acceptance
Confidence: 2: I have broad familiarity with this field but little or no direct research experience on this topic.
Official Review of Submission57326 by Reviewer aBh8
Official Reviewby Reviewer aBh822 Oct 2026, 17:26 (modified: 06 Nov 2026, 18:09)EveryoneRevisions
Paper Summary:

The authors focus on a practical issue with feature-conditioned drafters: because the drafter reads the target’s hidden states, it degrades when the target is LoRA-fine-tuned and becomes incompatible when the target is replaced by a model with a different hidden dimension. To handle this, the authors propose RelaySpec, which keeps the drafter frozen and trains only one linear map for each target feature stream. The maps are merged into the drafter’s fusion projection before inference, so there is no runtime overhead. The proposed method is verified on Qwen3-4B/8B with DFlash and EAGLE-3 drafters.
Presentation: 3: Clear and easy to follow.
Informativeness: 2: I learned something interesting or useful.
Soundness: 2: I have minor or fixable concerns about the paper’s soundness.
Critical Strengths:

    The motivation is reasonable and the method design is straightforward. Merging the maps into the existing projection means the adapted drafter runs exactly as before, and a single frozen drafter can serve several LoRA targets.
    The choice of a different loss for the two settings is well argued and backed by ablation.

Critical Weaknesses:

    For the contribution to be significant, the comparison that matters is against simply LoRA-tuning the drafter rather than against the unadapted drafter. A drafter LoRA can also be merged for single-target deployment, and in multi-target serving it can be swapped per request just like RelaySpec’s maps (this is what methods like S-LoRA do), so the “frozen drafter” property does not buy much on its own. The paper does run this controlled comparison, but in Appendix Table 21, which I found somewhat odd given how important it is. There, drafter LoRA comes close to the proposed maps (HM 1.418 vs. 1.445), and outside of KiCad there is no clear advantage for the maps at all.

    RelaySpec seems to help little in domains the drafter already handles reasonably well (e.g., NanoCoder), which is not too bad in itself and somewhat expected. But since KiCad contributes most of the average throughput gain on the LoRA targets (2.09× versus 1.09–1.41× elsewhere), I wonder whether the map approach only works well on particular tasks.

Questions For Authors:

    Were the baselines in Table 6 trained with the same loss? The ablations suggest the loss has an effect on speedup, and it seems OmniDraft is trained with a reverse-KL loss while RelaySpec uses AUF.

Flag For Ethics Review: No
Rating: 2: Weak rejection
Confidence: 3: I am familiar with this topic and its relevant literature.
Official Review of Submission57326 by Reviewer 24zd
Official Reviewby Reviewer 24zd20 Oct 2026, 18:31 (modified: 06 Nov 2026, 18:09)EveryoneRevisions
Paper Summary:

RelaySpec adapts a pretrained speculative drafter to a different target model by learning linear maps between the target’s hidden features and the feature space expected by the drafter. Both models remain frozen during adaptation, and the maps can be absorbed into the drafter’s existing fusion projection for inference. The paper uses accept-until-fail supervision for LoRA-adapted targets and feature reconstruction for transfer between models. Experiments cover DFlash and EAGLE-3, several adaptation settings, and concurrent serving. The results show substantial gains over an unadapted drafter, with performance approaching that of a native drafter in several same-family transfers.
Presentation: 3: Clear and easy to follow.
Informativeness: 2: I learned something interesting or useful.
Soundness: 2: I have minor or fixable concerns about the paper’s soundness.
Critical Strengths:

The paper identifies a useful way to reuse a feature-conditioned drafter. Its strongest contribution is the finding that linear adaptation at the target–drafter interface can recover substantial performance while leaving the drafter’s transformer frozen. Absorbing the maps into the existing projection also makes the approach straightforward to deploy. This is particularly relevant when several adapted targets need to share a drafter.

The experimental support goes beyond an isolated improvement over an unadapted baseline. The paper evaluates two drafter families, compares against adaptation methods and alternative trainable components, and includes concurrent serving. The reported 1.77× throughput improvement over the unadapted drafter at 32 concurrent clients is useful evidence that the gains survive a serving setting. The appendix also provides training-cost accounting and repeated fits, which make the practical claims more credible.
Critical Weaknesses:

The ablations leave some uncertainty about what specifically makes the proposed recipe effective. Appendix I.1 includes a direct fusion-projection update, but it uses the same learning rate and update budget as the maps. Since the maps ultimately produce a modified fusion projection, a separately tuned projection baseline matters: the observed difference may depend substantially on optimization and parameterization. Likewise, Table 22 compares complete training recipes rather than varying only the objective. It supports the selected recipes, but provides less direct support for the paper’s explanation of why LoRA adaptation and cross-model transfer require different supervision. These issues do not undermine the measured speedups, but they weaken the interpretation of the ablations.

The independent validation of transfer is narrower than I would like. Near-native performance is most convincing for same-family transfers; for Llama-3.1-8B, Table 3 reports only 66.5% of native-drafter throughput on chat, although other workloads fare considerably better. Appendix A.2 also states that the evaluation prompts in Tables 3 and 4 were used during method development. The fresh-prompt check is helpful, but covers only one transfer direction and two workloads. This leaves uncertainty about whether the broader transfer results hold beyond the settings used to develop the method.
Questions For Authors:

Parameterization comparison: Was the direct fusion-projection baseline tuned with its own learning rate? How sensitive is its gap to RelaySpec to that choice? A matched-budget comparison after separate tuning would help establish the benefit of learning per-stream maps.

Objective comparison: Which training settings differ between the objective recipes in Table 22? Do you have a comparison that holds the data, initialization, and optimization schedule fixed while changing only the loss? This would help distinguish evidence for the proposed explanation from evidence that the complete recipes work well.

Independent evaluation: Which method or hyperparameter choices were made using the evaluation prompts in Tables 3 and 4? Is fresh-prompt evaluation available for the reverse same-family transfer or the cross-family setting? Those results would materially affect my confidence in the generality of the transfer claims.
Flag For Ethics Review: No
Details Of Ethics Concerns:

None
Rating: 3: Weak acceptance
Confidence: 3: I am familiar with this topic and its relevant literature.