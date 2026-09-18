# Phase 2 — reuse a pretrained drafter across target models

Updated 14 September 2026. This is the cross-transfer extension of the LoRA deployment study. It supersedes the previous Phase 2 grid and contradictory scope updates. Completed measurements remain in [phase2_results.md](phase2_results.md); removing future work does not remove existing results.

**Decision:** keep P1–P3 **T1 only**, with P3 as MSE50 example-count scaling on T1, focus P4 on the MSE-versus-token-loss mechanism in T1, and extend P5 concurrent vLLM serving to T1–T4. **P2 is closed: no additional architecture sweep.** T2–T4 each receive only one selected MSE50 / 8,192-example / three-epoch fit and P5 serving evaluation. The user’s “8096” is interpreted as the existing 8k recipe (8,192), not a new size. No T2–T4 P1, P2 or P3 sweep, no AUF refinement, and no extra standalone results grid is scheduled. Reuse its completed T1 controls to justify a practical architecture, with the limitations below.

**Running first:** MSE50 / 8,192-example epoch-3 parent, followed by AUF on 4,096 or 8,192 overlapping or non-overlapping examples. Three continuous AUF epochs; **only epoch 3 is evaluated**, on MATH, GSM8K, Code and Chat, 128 prompts each. Two unseen fits are already trained. Job **34037** runs the two seen fits sequentially on two node08 GPUs; job **34036** evaluates on four node09 GPUs. These jobs stay the highest priority. The scheduler prevented the eight-GPU arrangement; six are allocated. No other old sweep is resumed by this document.

## 1. The paper story and what the evidence supports

**Proposed cross-transfer section title: “Reuse the drafter, align the interface.”** The main paper should still lead with multi-LoRA deployment. This extension asks whether the same interface principle also lets us reuse a drafter when the target changes size or family.

The common contribution is adaptation of the interface to a frozen pretrained drafter, avoiding a separate full drafter-training program for each target. The two settings need not share a winning objective:

- **LoRA targets:** source and target widths match. Identity maps preserve a usable initial interface; token objectives can improve proposals for the adapted target and workload.
- **Cross-size targets:** rectangular, randomly initialized maps must first make new-target features useful to the old drafter. Paired source-feature reconstruction is an effective recipe in T1. Whether its advantage is caused by representation compatibility, optimization, or supervision coverage is the mechanism question, not a settled theorem.
- **Deployment:** fold linear maps into fusion. The source teacher runs offline for MSE supervision, never in the mapped inference path. Measure the cost of preparing that supervision as well as fitting.

This is a plausible coherent ICLR submission direction, not an acceptance prediction. The valuable finding would be **when a drafter can be reused, how much performance survives, and why the useful adaptation objective changes**. Neither universal AUF superiority nor universal MSE superiority is needed. Do not claim that training a smaller drafter from scratch is unnecessary: we reuse an already pretrained source drafter and do not have a matched from-scratch training comparison.

### Evidence anchoring the story

T1 uses a Qwen3-8B target with the Qwen3-4B-trained DFlash body. Entries below are native-relative **mean-request-throughput ratios**, not percentages of saved latency. All four-task rows use the same fixed evaluation prompts. Fit minutes exclude feature extraction and setup.

| Five-map recipe | Fit minutes | MATH | GSM8K | Code | Chat | Four-task geometric mean |
|---|---:|---:|---:|---:|---:|---:|
| MSE100, 8k, 3 epochs | 53.90 | 0.9979× | 0.9901× | 0.8283× | 0.8914× | 0.9241× |
| **MSE50, 8k, 3 epochs** | **17.79** | **0.9986×** | **0.9753×** | **0.8322×** | **0.8882×** | **0.9211×** |
| MSE50, 4k, 3 epochs | 9.56 | 0.9764× | 0.9422× | 0.7522× | 0.8096× | 0.8652× |
| Decaying CE, 8k, 3 epochs | 28.24 | 0.8858× | 0.9187× | 0.4060× | 0.5733× | 0.6597× |
| AUF, 8k, 3 epochs | 31.64 | 0.8837× | 0.9107× | 0.3850× | 0.5578× | 0.6447× |

The completed 16k MSE50 endpoint costs **37.21 minutes**, with ratios **0.9989 / 0.9848 / 0.8477 / 0.9053** on MATH/GSM8K/Code/Chat. MATH is already near native at 8k; Code and Chat improve with more examples but remain slower. That is a domain-dependent sample-efficiency result, not full performance retention everywhere.

MSE uses LR $10^{-3}$ and paired prompt-plus-response supervision; AUF/decay use LR $10^{-4}$ and response token blocks. Therefore the table establishes the strongest **tested recipe**, not an isolated causal effect of the loss formula. Native-body LoRA AUF achieves **1.0502 / 1.0951 / 1.0244 / 1.0275×** in 31.79 minutes; preserve that stronger practical comparator and label its different, target-native draft backbone.

The existing 4k-parent AUF follow-ups reached 1.0445× native on GSM8K but not native parity across all domains. They do not answer the current 8k-parent question. The four priority runs will determine whether warm-start AUF is useful or a costlier domain-specific tradeoff. Do not write their conclusion in advance.

The LoRA coverage results give a useful contrast: MSE50 is **1.0111× / 1.1905× / 0.9772×** native for GSM8K/KiCad/NanoCoder, and the reported AUF counterparts are faster. LoRA and T1 differ in initialization, target, data, dimensions, and some feature-backend contracts. Their difference motivates a mechanism study; it does not isolate model change as the sole cause. Sources: [LoRA coverage and T1 results](phase2_results.md), [five-W LoRA mechanism](experiment_logs/2026-09-13_dflash_fivew_mechanism.md).

### Architecture claim from completed P2

Five full maps with frozen source fusion are a justified simple choice. On Code, five-W MSE50 reaches **0.8322×** native, versus **0.4682×** for the best completed joint token-loss control. But joint decay (**0.4682×**) also beats five-W decay (**0.4060×**) on Code. Thus five W are not universally the best architecture under every objective. The existing architecture table supports selecting five-W MSE as a cost/performance recipe; it does **not** isolate architecture from loss or establish optimality among all MSE architectures. No new architecture sweep is needed for the narrower sufficiency claim.

## 2. Exact method and fixed recipe

Arrows name the source drafter's original target followed by the new deployed target. Hidden vectors flow in the reverse direction through the maps.

| Pair | Source drafter → deployed target | Claim it tests | Native comparison |
|---|---|---|---|
| T1 | Qwen3-4B → Qwen3-8B | Reuse a smaller draft body | Qwen8B-native DFlash available |
| T2 | Qwen3-8B → Qwen3-4B | Reverse direction; separate reuse from smaller-body advantage | Qwen4B-native DFlash available |
| T3 | Llama-3.1-8B → Llama-3.2-3B | Replication within another family | No compatible native draft established; use AR, mark native N/A |
| T4 | Qwen3-4B → Llama-3.1-8B | Cross-family and cross-tokenizer transfer | Llama8B-native comparison requires the audited pair contract |

Let $h_i^t$ be one of five target features, $h_i^s$ the paired source feature on the same textual prefix, $F_i$ the original source fusion block, and $N_s$ its frozen RMSNorm. Train only

$$
W_i\in\mathbb R^{d_s\times d_t},\qquad
c_W=N_s\left(\sum_{i=1}^5 F_iW_i h_i^t\right),\qquad
c_s=N_s\left(\sum_{i=1}^5 F_i h_i^s\right).
$$

T1 has $d_s=2560$, $d_t=4096$, and **52,428,800 trainable parameters**. Keep fusion, normalization gain, body, embeddings and head frozen. Seeded Xavier initializes rectangular maps. Export $G=[F_1W_1,\ldots,F_5W_5]$ once, retaining $N_s$; inference does not execute five extra matrix products.

For $D(u,v)=\|u-v\|_2^2/(\|v\|_2^2+10^{-6})$, use

$$
L_{\mathrm{MSE}}=\frac1B\sum_{b=1}^B\frac1{|S_b|}\sum_{p\in S_b}
\left[\frac15\sum_{i=1}^5 D(W_i h^t_{bpi},h^s_{bpi})+D(c_{W,bp},c_{s,bp})\right].
$$

Each example is normalized over its own positions before averaging examples. **MSE50** samples half the prompt positions and half the response positions separately, rounding up, without replacement; token-hash/segment seeds fix the sample across epochs. Padding is excluded. Both teachers process the entire causal sequence before selected features are persisted. Sampling features is not encoding isolated tokens. Reuse the verified MSE50 implementation rather than the older sparse MSE runner.

For scaling, fix three epochs, final checkpoint, LR $10^{-3}$, AdamW, zero weight decay, clip 1, 5% warmup/cosine, seed 42, global batch 8 (two GPUs × two examples × two accumulation steps), FP32 trainable maps/reductions and BF16 frozen features/export. Rollouts cap at **4,096 response tokens**. Vary only unique example count. No AUF refinement in the scaling curves.

AUF/decay comparisons retain the pinned existing block contract: clean anchor plus 15 masked predictions, causal preceding target context, no cross-block attention, 32 response anchors/example. For valid-position mask $m_j$ and gold-token probability $q_j(y_j)$,

$$
L(w)=\frac{\sum m_j w_j[-\log q_j(y_j)]}{\sum m_j w_j},\quad
w_j^{\rm decay}=e^{-(j-1)/7},\quad
w_j^{\rm AUF}=\operatorname{stopgrad}\prod_{k<j}\mathbf1[\arg\max q_k=y_k].
$$

AUF includes the first wrong token. Invalid padding does not terminate support. Keep the implemented average of four locally normalized GPU/microbatch losses. No hybrid tail or newly substituted verifier. [DFlash](https://arxiv.org/abs/2602.06036) and [Spec-AUF](https://arxiv.org/abs/2607.01893) are prior work; our contribution is the reuse study and its findings, not invention of these objectives.

Standalone evaluation retains the pinned Transformers DFlash path, one request on one L40S, 128 fixed prompts per domain, greedy nonthinking decoding, 2,048 generated-token cap and warmups excluded. MATH/GSM8K/Code/Chat are reported separately; Code/Chat are LiveCodeBench/UltraFeedback-derived, not HumanEval/MT-Bench. Preserve prompt IDs and full output tokens. Use paired prompt bootstrap intervals for speed/latency comparisons; they quantify workload sampling, not repeated-run hardware variation. Existing benchmark-informed recipe selection is exploratory, not an untouched confirmation. Reconcile public training-dataset attribution from generation metadata before claiming from-scratch reproduction; cached IDs and hashes alone establish saved-cohort reproduction.

**T4 exception:** different tokenizers require proven common textual-prefix boundaries and sequence retokenization of proposals before target verification. Fifty percent means half the eligible aligned prompt boundaries and half the eligible aligned response boundaries, with total token coverage reported separately; it cannot honestly mean half of every token in both vocabularies. The current T4 code used a smaller boundary budget and needs this coverage change and validation before the MSE50 study. Its AUF source-token surrogate is not literally target-token acceptance. The existing custom Transformers bridge is not a validated production vLLM integration. See [T4 contract](experiments/dflash_phase2_20260913/t4/README.md).

## 3. Completion and remaining work

Status is based on saved complete cohorts and current Slurm jobs, not old authorization or filenames. Historical rows remain available but are not automatically compatible with the new recipe.

| Component | Established so far | Remaining under this plan |
|---|---|---|
| T1 P1 loss/recipe selection | Eight 4k/8k recipes, all four tasks; native/body and EAGLE standalone rows; MSE50 16k endpoint | Priority warm-start comparison; stronger loss attribution only if P4 controls support it |
| Priority MSE → AUF | Both unseen fits and seen4k fit trained; epoch-3 evaluation underway; seen8k training follows | Complete four fits × four domains at epoch 3; all other warm-start cells excluded from active scope |
| P2 architecture sweep | Ten selected T1 architecture/loss fits and 20 Math/Code evaluations complete | **Closed; no further P2 jobs** |
| T1 P3 | Matching MSE50 4k/8k/16k, three epochs, all four tasks complete | 1k/2k points |
| T2 deployment fit | 4,096 target4B rollouts; earlier 4k token-loss/body fits and feature work recorded | One MSE50 8k fit for P5; paired feature coverage and missing records beyond verified 4k |
| T3 deployment fit | Earlier 4k AUF/decay fits and all four task results, AR controls, partial architecture evidence | One MSE50 8k fit for P5; cohort/coverage audit; no native-retention claim without a native draft |
| T4 deployment fit | Custom bridge preflight and historical AR task rows | One MSE50 8k aligned-boundary fit for P5; full transfer result not established |
| T1 P4 | Three-loss geometry; 17 complete Math inference cohorts on AUF; Code parent measured | Direct tests of why MSE outperforms token-loss recipes; do not relabel old AUF interventions as MSE evidence |
| T1 P5 | Mapped clients4/8 completed, 512 requests each; their outputs match across concurrency | Matched AR/native/EAGLE serving controls and remaining client counts |
| T2/T3/T4 P5 | No completed matched serving curves established | Pair-specific vLLM integration, validation, then concurrency curves |

T3 historical five-W token-loss results already include regressions on Chat and weak Code performance. Preserve these as evidence that transfer is not automatically profitable; they are not results of the newly selected MSE50 recipe. Existing T2 fits and T3/T4 AR measurements must not be described as “nothing has run.”

## 4. P1 — T1 loss and transfer confirmation only

Use the existing T1 main **MSE50, 8k, three-epoch** endpoint, shared with P3. Main rows are mapped DFlash, unchanged native DFlash and AR on all four domains. Reuse the completed native-body and EAGLE controls. Finish only the already-running bounded warm-start comparison; retain completed T2/T3 historical results in the appendix without launching additional P1 comparisons for them.

**Loss and architecture selection is T1 only.** T2–T4 each receive one deployment fit using the selected MSE50 recipe: 8,192 examples, three epochs, LR $10^{-3}$. Those fits support P5; no extra T2–T4 standalone 128-prompt grid, loss comparison, size sweep, or fallback 4k fit is planned. Required small correctness checks remain prerequisites for serving. If a pair lacks 8k usable records, resolve its data requirement before fitting rather than silently changing N.

Keep the four T1 warm-start rows as one bounded cost-benefit check. Seen4k/8k use the first 4k/8k records of the 8k MSE cohort; unseen4k/8k use the next 4k/8k. Thus unseen8k uses 16k total unique examples across stages; compare it with the existing 16k MSE-only endpoint as well as its 8k MSE parent. Do not attribute a difference solely to AUF when total data also increased.

## 5. P3 — MSE50 sample-efficiency scaling on T1 only

**Grid:** $N\in\{1024,2048,4096,8192,16384\}$, one seed, three epochs, fixed recipe above, all four tasks at every point. Nested unique T1 subsets; reinitialize maps from the same seeded initializer at each N. Do not continue a smaller-N checkpoint and label it a fresh larger-N fit.

This is **five T1 fit points / 20 task evaluations**, before reuse. Matching 4k/8k/16k results already provide three points and 12 task evaluations. **Only two new fits (1k/2k) and eight task evaluations remain.** P1 reuses the 8k endpoint. No loss, rollout-cap, rank, epoch or learning-rate dimension is multiplied into P3.

T1 has a verified 16k saved cohort, so these two smaller points need no new rollout generation. T2–T4 have no scaling curve in this plan: prepare only the 8k records needed for their single deployment fit. Check usable IDs, tokenizer/prefix alignment, model revisions, sequence lengths and MSE coverage; price any missing generation/extraction before submission. Source and target features are reusable preparation costs.

Required T1 plots, separated by domain:

1. Native-relative throughput and measured native-relative latency versus unique training examples; use AR-relative metrics when native is unavailable.
2. Average acceptance length and acceptance survival $P(L\geq k)$ versus N.
3. Performance versus fitting GPU-hours and versus total preparation-plus-fitting GPU-hours, with shared-cache amortization explicit.
4. Held-out feature/context reconstruction error versus N, using a fixed diagnostic sample separate from training.

Call these **sample-efficiency/scaling curves**, not a discovered scaling law. Fixed epochs make updates increase with N; the x-axis changes both data and compute. Do not infer a universal power law from five points or fit a positive native-gap power law when the gap changes sign. Plot measured points and uncertainty; a fitted functional law is optional only if its diagnostics warrant it.

## 6. P4 — why reconstruction helps cross transfer more than token training

**Core hypothesis:** an identity-initialized LoRA interface begins near useful source-drafter inputs, whereas a rectangular cross-size initializer does not. MSE supplies direct source-space targets; token objectives must discover useful features through a frozen nonlinear drafter. AUF can additionally truncate supervision early while proposals are poor. This predicts an initialization/compatibility bottleneck, not an inherent inability of AUF to transfer.

The existing T1 geometry is consistent with this hypothesis:

| 8k / three-epoch checkpoint | Prompt context error | Response context error | MATH × native | Code × native |
|---|---:|---:|---:|---:|
| MSE50 | 0.216170 | 0.136147 | 0.9986 | 0.8322 |
| Decay CE | 1.189191 | 0.899731 | 0.8858 | 0.4060 |
| AUF | 1.228544 | 0.940413 | 0.8837 | 0.3850 |

Those geometry numbers come from **64 training records / 7,090 sampled positions**, not unseen examples. MSE was optimized to lower such error; this table alone is not a causal explanation. Keep the completed AUF rank/removal probes as appendix evidence about that checkpoint, not the main explanation of the loss gap. For example AUF delta-rank128 retained only 0.7902× its parent's TPS on Math, and rank2 only 0.1503×; low-rank LoRA conclusions therefore do not transfer automatically.

### A. Measure compatibility and learning signal on common inputs

No new fit. Compare initializer, MSE50, cold AUF, cold decay and the current MSE→AUF endpoints on exactly the same diagnostic examples, prefixes and anchors. Include prompt and response segments separately. Reuse corresponding LoRA measurements only where contracts match; otherwise mark a missing matched contrast instead of manufacturing one.

Measure layer-relative error, post-RMS context error, source-feature cosine, vector norms, ordinary CE, first-failure position, correct-prefix length, and AUF supervised positions per block. Report AUF support as $1+K$ capped by valid block length, where K is the number of correct leading predictions. A low AUF scalar loss with little support is not directly comparable with full-block CE.

Where epoch checkpoints survive, plot the same diagnostics along training. On identical small batches measure per-layer gradient norm and the fraction of anchors with early failure. High gradient norm is not automatically useful direction; pair it with observed changes in feature error and proposal correctness. A frozen body still backpropagates to W under CE; it is not disconnected.

### B. Test the starting-point explanation using the running study

Compare cold AUF with MSE→AUF on the same evaluation cohorts, and compare each warm-start endpoint with its own MSE parent. Seen arms test whether AUF can exploit an established interface without acquiring new examples; unseen arms add both distribution coverage and a new objective. Warm and cold training have different total updates and initial optimization history, so report that rather than claiming a pure initialization ablation.

Interpretation is falsifiable: if warm-start AUF remains worse than MSE on Code, then “AUF only needed a usable initializer” is insufficient. If it improves token CE but reduces held-out acceptance, investigate the accepted-prefix distribution rather than calling lower CE a success. If it improves only in-domain outputs, the result supports a generalization tradeoff.

### C. Small causal feature-restoration intervention

No training. For each cold token-loss map define

$$
W_i(\alpha)=(1-\alpha)W_i^{\rm token}+\alpha W_i^{\rm MSE}.
$$

Evaluate **only $\alpha=0.5$** for AUF and decay on Math and Code; the two endpoints already exist. This adds **four full 128-prompt cohorts**, not a mixing sweep. Fold these linear maps normally, so the intervention adds no runtime hook overhead. Measure representation error, CE, acceptance, latency and throughput together. Recovery toward the MSE endpoint supports the usefulness of the restored interface; interpolation alone does not prove that reconstruction error is the only causal variable. If later analysis needs a norm-matched random control, specify its question and cost before adding it.

### D. Bounded confound checks before claiming “MSE is the superior loss”

Proposed, not launched: **two cold token-loss fits at LR $10^{-3}$** (AUF and decay, T1 8k/three epochs), plus **one MSE50 response-only fit** at the same 8k recipe. Evaluate Math/Code first. This is three targeted controls, not P2 or a tuning sweep. Reuse original LR $10^{-4}$ token fits and prompt-plus-response MSE as counterparts.

The LR checks test whether cold token objectives were simply undertrained at their chosen step size. The response-only MSE control tests the value of direct prompt supervision; it still differs in information and position count from CE and must not be called a completely matched supervision test. If these controls are not affordable, retain the narrower “best tested recipe” claim. Never silently assert they passed.

### Mechanistic interpretation to seek

The mathematical distinction is the gradient path. A layer reconstruction term contains a direct residual signal proportional to $(W_i h_i^t-h_i^s)(h_i^t)^\top$ after its declared normalization. CE reaches W through the frozen drafter Jacobian and the vocabulary loss. Poor initial features and truncated AUF support could make the latter harder to optimize. This is an explanation to test with A–D, not a theorem that CE cannot learn rectangular maps.

Lower source error is neither necessary nor sufficient for acceptance: two source-compatible maps can yield different target-token rankings. Conversely, the source teacher itself may not provide optimal proposals for the new target. Use the Code/Chat residual gap and LoRA counterexamples to bound the explanation.

Every inference intervention must report a table with latency seconds/reduction, native speedup, average acceptance, acceptance survival and full output agreement. No energy percentage or CE change substitutes for a decoding measurement. Diagnostics on training samples remain explicitly labeled; use fixed held-out diagnostic inputs for generalization claims.

## 7. P5 — concurrent deployment, T1–T4

For T1, reuse its P1 MSE50 endpoint; for T2–T4, use their single selected-recipe 8k MSE50 fit, with **clients 1/4/8/16/32** and replenished request concurrency. Same 512-request four-task mixture (128/task), ordering, greedy nonthinking prompt contract, BF16 target, 2,048 response cap and warmed L40S runtime. Compare AR, mapped DFlash, native DFlash wherever a release exists. T1 also retains the already-required target-native EAGLE-3 baseline. No new router, no new draft-body fitting, no extra serving architecture grid.

| Pair | Methods | Serving configurations | Established complete |
|---|---|---:|---|
| T1 | AR / native DFlash / mapped / EAGLE-3 | 20 | Mapped clients4/8 only; matched reference rows missing |
| T2 | AR / native DFlash / mapped | 15 | None established for this contract |
| T3 | AR / mapped | 10 | None established; native is unavailable |
| T4 | AR / native DFlash / mapped with sequence bridge | 15 | None established; production bridge unvalidated |

Total **60 configurations / 30,720 requests**, with two historical T1 mapped cells potentially reusable after contract matching. Do not combine Transformers standalone ratios with vLLM serving denominators. T3 must not receive a fabricated native-retention column. T4 requires pinned proposal retokenization, prefix/KV rollback, EOS/stop handling and continuous-batching validation; the small old bridge check does not establish correctness or speed under concurrent serving.

Report aggregate tokens/s, mean per-request tokens/s, TTFT p50/p95, request latency p50/p95, measured peak memory, acceptance length/survival and exact output agreement. Use target-token units for T4 and report source-proposal lengths separately. Count bridge/retokenization time in deployment latency. Pair-match references at each concurrency; a faster transferred draft can lose its advantage when target verification or memory scheduling dominates.

## 8. Define retention, practical value and correctness precisely

Let $T_A,T_N,T_M$ be summed request times for matching AR, native-drafter and mapped runs on the same workload. Distinguish:

$$
S_{\rm latency}=T_N/T_M,\qquad
R_{\rm saved}=\frac{T_A-T_M}{T_A-T_N},\qquad
S_{\rm TPS}=\overline{\mathrm{TPS}}_M/\overline{\mathrm{TPS}}_N.
$$

$S_{\rm latency}=1$ means equal total latency; $R_{\rm saved}=1$ means retaining all native saved latency versus AR. The latter requires a positive denominator and a valid matched AR comparison. Neither is automatically the same as a mean-request-TPS ratio. “99.86% of native throughput” must not be renamed “99.86% of native latency reduction.” When native is unavailable, report AR-relative speed and omit native retention.

Current T1 mapped outputs match native DFlash on the completed 128-prompt cohorts. **Native versus standalone AR matches only 41/128 Math, 62/128 GSM8K, 32/128 Code, 22/128 Chat.** These observations do not certify identical-output AR acceleration. Existing small BF16 logit traces explain their inspected cases, not every full-set disagreement. For paper claims involving AR saved latency, complete the relevant matched-output audit or retain explicit descriptive-timing qualification. New runtime differences cannot be waived automatically.

For stage costs, approximately

$$
t_{\rm output\ token}\simeq\frac{t_{\rm draft}+t_{\rm verify}+t_{\rm scheduling}}{\tau},\qquad
S_{\rm end-to-end}=\frac1{(1-f)+f/s}.
$$

Here $\tau$ is emitted tokens per verification, f the original time fraction accelerated, and s its local acceleration. This separates acceptance from a smaller draft's lower cost. Measure representative stages separately from uninstrumented headline timing. Pretrained source-drafter training cost is inherited, not zero; our adaptation fits do not measure it.

Compare AUF refinement cost with **MSE-only**, not just native. If mean seconds saved per deployment request is $\Delta t>0$, break-even requests are $C_{\rm extra}/\Delta t$ for consistent wall-clock accounting. For monetary or GPU-hour accounting use incremental preparation/training GPU-hours divided by saved inference GPU-hours/request. If $\Delta t\leq0$, that workload has no time-based break-even. Show per-domain and declared traffic-mixture results before calling refinement “not worth it.”

## 9. Execution order, budget and paper deliverables

1. **Finish the four priority T1 warm-start endpoints.** Epoch3 only, all domains, existing jobs. Report results and incremental costs; do not multiply the scope.
2. Finish the two T1 P3 points (1k/2k). Audit T2–T4 data and prepare one 8k MSE50 deployment fit per pair; price missing 8k preparation. No T2–T4 P1–P3 work.
3. Run compact P4 A–C using existing artifacts; propose D with its exact cost. These are the mechanism priority, replacing generic AUF-only geometry expansion.
4. Finish T1 P5 matched controls, then implement and validate T2/T3/T4 concurrent serving. Execute remaining P3 and serving cells as budget permits; unavailable data or unsupported production bridges remain explicitly incomplete.

The last reconciled ledger records **540.93/600 GPU-hours used**, with **16 GPU-hours reserved** for the current priority jobs and about **43.07 unreserved**. Reconcile actual usage when jobs end. The full new P3/P5 plan is **not yet priced or established to fit that balance**. P3 now has only eight remaining task cohorts (1,024 requests), about 1.43 evaluation GPU-hours using the observed T1 average of roughly 43 minutes per four-domain checkpoint, before setup and validation. There are also three single 8k deployment fits for T2–T4, not a scaling grid. P5 remains 58 potentially new serving cells (29,696 requests). Concurrent P5 costs must be measured from serving wall time. Do not hide new data-generation, source-feature extraction, failed-job, or idle-allocation costs.

Only the current priority jobs are launched by this revision. The broader plan requires concrete per-stage estimates and validation before execution; it does not authorize exceeding the 600-GPU-hour limit. Up to eight assistant GPUs may run simultaneously, subject to actual availability; independent user jobs are excluded.

Paper placement:

- Main LoRA deployment contribution stays central.
- One cross-transfer deployment table from P5: per-pair/per-domain performance, acceptance, preparation and fit costs, source/native draft sizes, missing-native labels.
- One T1 loss/recipe and cost comparison; completed architecture controls support the selected simple interface, with full P2 results in the appendix.
- One T1-only MSE50 sample-efficiency figure; do not mix historical 512-rollout or differently sampled results into the fixed-recipe curve.
- One mechanistic figure connecting initialization, source-context compatibility, AUF supervision support and causal acceptance changes; report contradicted hypotheses too.
- One concurrent-client figure across validated pairs, preserving saturation and slowdown cases.

Success is evidence that a cheap-to-fit linear interface can reuse an existing drafter for useful target changes, with a measured scope and explanation. Full native parity on every domain, universal loss superiority, a universal scaling law and native-from-scratch training equivalence are not assumed completion conditions. T4 remains a real requested experiment; if its bridge or data prevents a completed result, report that limitation rather than silently relabeling T3 as cross-family evidence.
