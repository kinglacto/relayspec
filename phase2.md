> **Completed extension:** [new_phase2.md](new_phase2.md) contains all four-dataset MLP and three-linear-map EAGLE results, exact recipes, 5W comparisons and fitting costs. Both fits and all eight evaluations are complete; results are included in the Phase2 paper.

> **Completed — 15 September 2026:** selected T1–T4 training and standalone evaluations, all52 optimized non-AR serving cells, and paper integration are complete. T1 clients1/8/16/32; T2–T4 clients16. Results: phase2_results.md; manuscript: papers/phase2.pdf. Complete historical T1/T3 Transformers AR measurements are included. Concurrent AR remains deferred; T2 standalone AR is partial and T4 standalone AR is absent.

# Phase 2 — cross-target transfer with five learned maps

Updated 14 September 2026. **Canonical standalone evaluation: Transformers. Recipe approved: five maps, 16,384 examples, 25% prompt+response coverage, three epochs, normalized layer + context MSE, AdamW LR 0.001. The three-cell extension is complete. Appendix J is supplementary only.**

Results belong in [phase2_results.md](phase2_results.md).

## 1. Decisions and scope

- **Keep our completed T1 studies:** MSE size/coverage results, token-loss and architecture comparisons, MSE→AUF refinement, and mechanistic probes. Alternative architectures appear only as explicitly labeled controls, not as the proposed transfer method.
- **Completed:** 25% coverage at 4k/8k/16k, alongside the existing 50%/100% cells. No further size/coverage sweep is planned.
- **Exclude all other RelaySpec result campaigns from the paper selection:** direct-context-map primary transfer, direct-map scaling, transferred EAGLE, family/tokenizer-transfer results, fit-budget controls and GB10 results. They cannot fill our five-map result tables. Existing LoRA-paper EAGLE baselines are unaffected by this exclusion.
- **vLLM concurrency is required, not optional:** T1 gets a concurrency curve; T2, T3 and T4 each get a single concurrency setting of **16 clients**, on every evaluation dataset.
- Use one selected five-map MSE training recipe for the new T1–T4 deployment experiments. Only model dimensions, pinned layer choices, target-generated training responses and necessary tokenizer handling change across transfers. No new T2–T4 architecture/loss/size sweeps.
- All three new fits and all 12 Transformers task cohorts are complete. vLLM is reserved for the separate concurrency study.
- **Appendix J is approved for supplementary material only:** label it as an independently trained T1 five-map 16k/25% experiment with stratified token sampling, position batching and single-request vLLM NuminaMath evaluation. Our sampling is a fixed subset within prompt/response segments, our loss averages examples equally, and our standalone evaluation is Transformers. Do not pool the results or use its checkpoint for our canonical concurrency curves. Other excluded RelaySpec campaigns remain excluded.

## 2. What the paper will say

The LoRA study demonstrates specialization of a shared drafter for adapted versions of a target. Phase 2 tests a harder change: the target itself changes size or family. In both cases, the method trains five feature maps while retaining the pretrained draft body and source fusion.

The intended evidence is:

1. **Transfer is possible with five maps:** measure how much target-native throughput is retained, where a native drafter exists, and compare against target AR for all transfers.
2. **The training recipe matters:** our T1 experiments compare MSE, token objectives and refinement, including negative Code/Chat results. Do not claim that MSE is universally better than AUF or that the loss alone caused the difference.
3. **Performance must justify fitting cost:** the extended original sweep chooses a useful operating point rather than declaring an arbitrary 16k/25% recipe optimal.
4. **The result matters under concurrent requests:** measure vLLM throughput and request latency, with the chosen recipe's actual checkpoint. Single-request results do not substitute for this experiment.
5. **Mechanism is supported by interventions:** relate compatibility errors and token predictions to measured acceptance and latency. Geometry alone does not prove speedup, and a probe is not designed to guarantee that MSE wins.

A failure on a transfer or workload remains a result. Neither native parity everywhere nor a fitted power law is assumed. The three-cell extension measures size/coverage sensitivity; it does not by itself establish a scaling law.

## 3. Exactly what the five-map method is

For each of five selected target layers, let $h_i^t$ have target width $d_t$. The source drafter expects width $d_s$. Train a bias-free rectangular map $W_i\in\mathbb R^{d_s\times d_t}$ for each layer. With the original frozen source fusion blocks $F_i$,

$$
\hat c=N_s\left(\sum_{i=1}^{5}F_iW_i h_i^t\right).
$$

Only the five $W_i$ train. Both teachers, the draft body, source fusion, source RMSNorm gain, embedding and vocabulary head remain frozen. Initialize rectangular maps with Xavier-uniform, seed 42. The separate completed initialization ablation uses rectangular identity maps; it does not change this selected Xavier recipe.

During inference, fold the products into one effective matrix:

$$
F_{\mathrm{effective}}=[F_1W_1,\ldots,F_5W_5].
$$

The original RMSNorm follows this matrix. **Five-map training does not require five extra matrix multiplications at deployment.** Do not substitute a directly trained context projection merely because its final export has the same shape.

Paired source features $h_i^s$ come from the same saved prefix. Define

$$
c_s=N_s\left(\sum_iF_i h_i^s\right),\qquad
D(u,v)=\frac{\|u-v\|_2^2}{\|v\|_2^2+10^{-6}}.
$$

The MSE objective is

$$
L=\frac1N\sum_{b=1}^N\frac1{|S_b|}\sum_{p\in S_b}
\left[\frac15\sum_{i=1}^5D(W_i h^t_{bpi},h^s_{bpi})+D(\hat c_{bp},c^s_{bp})\right].
$$

Here $b$ identifies a training example, $p$ a selected position, and $S_b$ its sampled prompt and response positions. Each example has equal total weight. Use the original record batching: global eight = two GPUs × two examples × two accumulation microbatches. Preserve the original record-normalized loss and optimizer loop.

## 4. Transfer identities

The arrow below identifies **the model whose drafter is reused → the new target**, not inference order.

| Transfer | Reused drafter's source → new target | Five-map dimensions, each | Target-native drafter control |
|---|---|---|---|
| T1 | Qwen3-4B → Qwen3-8B | $2560\times4096$ | Available |
| T2 | Qwen3-8B → Qwen3-4B | $4096\times2560$ | Available |
| T3 | Llama-3.1-8B → Llama-3.2-3B | $4096\times3072$ | Not present in the current pinned configuration |
| T4 | Qwen3-4B → Llama-3.1-8B | $2560\times4096$ | Available |

Preserve pinned model/drafter revisions and the five source/target layer lists in the existing pair configurations. T3 uses corresponding depth-spaced layers, not Qwen's layer indices copied into Llama.

T4 requires a validated tokenizer bridge: paired training features must represent matching text-prefix endpoints, and draft proposals must be converted and verified in the target tokenization. Reuse compatible code/data only after audit; do not reuse the excluded direct-map results or checkpoints. A bridge must support vLLM's concurrent request handling before its measurements are valid. This is unfinished implementation work, not an already demonstrated deployment.

## 5. Completed evidence retained from our experiments

| Experiment | Architecture and training recipe | Evaluation / status | Use in the paper |
|---|---|---|---|
| T1 MSE size | Five maps; 4k/8k/16k examples, 50% prompt+response coverage; three epochs; LR 1e−3 | Four separate 128-prompt Transformers tasks; complete | Original-data cost/performance curve, extended by the completed 25% Transformers cells |
| T1 MSE coverage | Five maps; 50% versus 100% at 4,096 and 8,192 examples; three epochs; layer+context MSE | Complete recorded cohorts | Whether dense supervision improves performance enough to justify cost |
| T1 cold token objectives | Five maps; 8k examples, 32 response anchors/example; AUF or decay CE; three epochs; LR 1e−4 | Four tasks; complete | Recipe comparison, not a learning-rate-controlled loss proof |
| T1 architecture controls | Five maps, direct fusion, joint map and low-rank replacements; 8k/three epochs under AUF/decay | Completed Math/Code controls | Explicit alternatives within our study; never label these controls five-map results |
| Native-draft body control | LoRA on the larger target-native drafter body; 8k/three epochs | Completed cohorts | Different pretrained backbone/capacity; not an interface-only control |
| T1 MSE→AUF | Start from five-map 8k/MSE50 epoch 3; AUF on 4k/8k new or overlapping examples; three more epochs; evaluate epoch 3 | Four fits × four tasks = 16 complete cohorts | Refinement helps GSM8K but hurts Math/Code/Chat versus the parent; charge both fitting stages |
| Historical cross-size ablations | Five-map size, normalization and rollout-length studies; direct-fusion alternatives labeled as controls | Completed final results in dflash_cross_size report | Supporting appendix; keep each original recipe and metric definition |
| T1 mechanism | Existing MSE/AUF/decay/warm checkpoints; offline common-input diagnostics and live midpoint interventions | Complete: job 34045 held-out diagnostic; job 34046 four live midpoint cohorts | Explain evidence for/against compatibility restoration; no new broad probe sweep |
| T1 initialization/LR intervention | Five rectangular identity maps; 8,192 examples, three epochs, LR1e−3 for MSE25/AUF/decay; original training rollouts; 128 prompts/task, Transformers cap2,048 | **Complete: three fits, 12/12 dataset cohorts, all native outputs match 128/128** | Completed probe supports retaining Xavier MSE: identity lowers MSE TPS on all four datasets; AUF/decay improve with the joint initialization/LR change but remain below MSE acceptance on every dataset. GSM TPS favors AUF despite MSE’s higher acceptance; timing noise is not established. Initialization and LR effects on AUF/decay are not isolated. See phase2_probe.md §10 and phase2_results.md. |
| LoRA mechanism context | Existing CE/AUF rank, directional, constant and five-map studies | Completed/partial as documented in wmech/interp | Connect to the LoRA paper; keep different architectures/objectives and missing validity checks explicit |

Our historical T1 standalone rows match native outputs in audited full cohorts, but native/AR agreement is only 41/128 Math, 62/128 GSM8K, 32/128 Code and 22/128 Chat. Report these limits. They do not certify bitwise-identical AR acceleration. New serving must establish its own correctness contract rather than inherit a waiver.

## 6. Original sweep extension — exactly three new runs

Use our original Phase 2 saved NuminaMath rollouts, teachers and feature cache. Response cap 4,096; five rectangular maps; layer + context MSE; seed42 Xavier initialization; three epochs; AdamW LR1e−3, zero weight decay, clipping1, 5% warmup/cosine; two-GPU global-eight record batching; final epoch only.

Quarter coverage retains ceil(segment length / 4) positions independently within prompt and response. It is a deterministic subset of the unchanged original 50% sample. Index source and target tensors at identical positions, fixed across epochs. No new generation or feature extraction is needed.

| Examples | New coverage | Train job | Evaluation job | Completed comparisons reused |
|---:|---:|---|---|---|
| 4,096 | 25% | 34098 | 34099 | 50% and 100% |
| 8,192 | 25% | 34100 | 34101 | 50% and 100% |
| 16,384 | 25% | 34102 | 34103 | 50% |

Exactly three fits and three evaluation suites. Each suite covers the original four datasets, 128 prompts each: 12 task cohorts in total. No additional percentages or new dense fits. Training jobs allocate two GPUs each; dependent evaluations allocate one, on node08 where the original cache is stored. All six jobs have finished; each evaluation suite completed 128 prompts on each of the four tasks.

**Transformers is canonical:** reuse the original runtime, model/drafter revisions, prompts, greedy settings, 2,048 evaluation cap, warmups and timing definitions. Compare with original native/AR controls and disclose their existing output-agreement limitations. Every newly exported checkpoint passes short/medium/long native-output checks on all four datasets before full evaluation.

Code and manifests: [dflash_mse25_20260914](experiments/dflash_mse25_20260914/). Six representative short/long/subset-boundary cache, loss, gradient and folding checks passed before submission. Keep fit seconds/GPU-hours, final loss, mean and pooled TPS, acceptance and output agreement. Add these rows to the original Phase 2 results.

### Recipe selection

**Approved selection: 16,384 examples, 25% prompt+response coverage, three epochs, final checkpoint, five maps, normalized layer + context MSE, AdamW LR 0.001.** Preserve section 6's original Xavier seed, record batching, warmup/cosine schedule and fixed sampling. No additional standalone screening sweep is planned.

The selected fit took 24.91 minutes versus 37.21 minutes for 16k/50%, about 33% less fitting time. Acceptance differs by less than 0.3% on each task. Its native-relative mean TPS is 1.0022× Math, 0.9940× GSM8K, 0.8416× Code and 0.9043× Chat. This is a cost/performance choice, not proof of a universal optimum or parity on every workload. Separate timing passes limit interpretation of small differences; these repeatedly inspected cohorts are development evidence.

Use our selected checkpoint for T1 serving and the same training recipe for T2–T4, with explicit handling of tokenizer alignment. Appendix J is supplementary support for the broad five-map method, not a substitute for our recipe selection or a matched canonical result.

## 7. Required vLLM deployment experiments

Use the selected recipe's checkpoint throughout each transfer's standalone and serving measurements. Do not combine different checkpoints into one curve.

**All datasets means four separately reported workloads:** MATH, GSM8K, LiveCodeBench and UltraFeedback/chat, using the existing fixed 128-prompt cohorts and target-appropriate prompt templates. Output cap 2,048, greedy decoding and nonthinking where supported. A pooled mixture does not replace the four per-dataset results. No additional mixed-workload sweep is requested here.

| Transfer | Concurrent clients | Datasets | Methods per dataset | Required scope |
|---|---|---|---|---|
| T1 | 1, 8, 16, 32 | All four | Target AR, target-native DFlash, transferred five-map DFlash | Full concurrency curve |
| T2 | **16 only** | All four | Target AR, target-native DFlash, transferred five-map DFlash | One deployment operating point |
| T3 | **16 only** | All four | Target AR, transferred five-map DFlash | Native column N/A unless a genuine compatible native drafter is established |
| T4 | **16 only** | All four | Target AR, target-native DFlash, transferred five-map DFlash | One deployment operating point, including bridge costs |

Planned complete measurements: T1 48 method×dataset×concurrency cells; T2 12; T3 8; T4 12. **Total 80 cells, 10,240 requests for one pass at 128 requests/cell, before compatible reuse.** Reuse existing cells only if checkpoint, prompts, cap, runtime, hardware and timing contract all match. The three Transformers evaluation suites are outside this serving inventory. Small validation passes and any justified repeats are additional work, priced separately. No ETA or GPU-hour promise is made before measuring these workloads.

Use one serving GPU per engine where memory permits, holding placement fixed across methods within a comparison. If tensor parallelism or different placement is required, state and price it rather than silently comparing unequal hardware. Sixteen clients means sixteen concurrent requests, not sixteen GPUs. Respect the current eight-GPU assistant-job cap and remaining recorded GPU-hour budget.

T3/T4 concurrent-runtime support is **not complete merely because an older Transformers bridge ran**. Audit the upstream DFlash runtime, layer capture, draft configuration, target verification, cache updates, and request isolation. Implement and document only necessary deviations. Do not fall back to excluded direct-context checkpoints or label Transformers timing as vLLM.

T1 non-AR serving is complete: all four datasets at clients 1/8/16/32, 128/128 native/mapped output agreement in each cell. AR remains deferred. See phase2_results.md for aggregate TPS and acceptance. T2–T4 response collection is complete:16,384 saved trajectories per transfer, including4,096 compatible reused trajectories. T2/T3 full non-AR evaluations are complete; T4 feature capture and training are complete; mapped serving validation and full evaluation remain.

## 8. T2–T4 training still required

Train one five-map MSE checkpoint per transfer using the recipe selected in section 6. Reuse compatible saved rollouts/features only when teacher revisions, selected layers, token alignment, coverage and source provenance match. The old configurations expose only 4k examples for several pairs; do not assume they already contain the selected larger corpus or dense features.

| Work | Status |
|---|---|
| Choose shared training count/coverage | Complete: 16,384 examples, 25%, three epochs, MSE |
| Audit T2–T4 caches against chosen recipe | Complete: 4,096 compatible trajectories per transfer imported; T3 pins the historical template date and records the unknown historical generation cap |
| Prepare missing target-generated responses / paired features | All16,384 responses per transfer are complete. T2:19,569,631 response tokens and paired features complete. T3:15,554,236 response tokens and paired features complete. T4:alignment and paired feature capture34215 complete. |
| Train chosen five maps for T2 | Complete: fit34195 and full Transformers/native+mapped plus vLLM16-client/native+mapped evaluations34225–34228. All four datasets match native outputs128/128 within each backend; both result tables are in phase2_results.md. |
| Train chosen five maps for T3 | Complete fit and full mapped evaluations34229/34232. Small vLLM check exact64/64. Full TF agrees with saved AR on242/512 prompts; all270 first disagreements reproduced as same-prefix target argmax flips by audit34257. Report descriptive TF metrics only, not certified identical-output AR speedups |
| Train chosen five maps for T4 with valid text-prefix alignment | **Training complete:** all16,384 paired feature records saved; capture34215 completed in86m14s and fit34217 in20m33s allocation time. Initial mapped check34259 failed because bridge history used reusable request slots. Request-ID/prefill-seed repair passed34276/34278:32/32 TF and64/64 vLLM matches. Full evaluations34280–34283 complete; native/mapped outputs match128/128 on every task in both engines. |
| Validate concurrent vLLM pipelines, especially T3/T4 | T1/T2 complete within-backend native checks; T3 small AR check64/64, no full AR equality certificate; T4 repaired mapped check passed64/64; full optimized results complete |
| Run all four datasets at 16 clients for T2–T4 | T2–T4 non-AR complete and reported; full AR deferred |

Do not import the friend's short-record or ≤32-position training recipes. If T4 requires a different sampling unit because tokenizers differ, explicitly define equivalent coverage over valid shared prefix endpoints before fitting; do not claim identical token-level supervision across incompatible vocabularies. Preserve the five-map objective and expose unavoidable differences.

## 9. Metrics, validity and mechanistic claims

- Standalone pooled TPS = total returned target tokens / sum of request times; also retain the arithmetic mean of request TPS as a separate field.
- Serving aggregate TPS = total returned target tokens / workload wall time, including drain. Report request latency, TTFT and TPOT with their measurement boundaries. Do not substitute mean-request TPS for aggregate throughput.
- Report speed ratios against the same target's matched AR/native controls, per dataset. T3 has no established native denominator; do not use the old transferred system as “native.”
- Report actual committed tokens/verification step and accepted-draft-plus-bonus proxy separately if their counting differs. Include acceptance survival where counters permit it.
- Preserve raw token sequences, finish reasons, lengths, request timing, checkpoint hashes, engine flags and GPU allocation. Target-token TPS across different tokenizers is not a common text-volume unit.
- Before scaling any new pipeline, pin upstream revisions and prompt/verifier contracts; run representative small checks and manually resolve disagreements. Do not scale an unexplained verification, alignment or request-isolation failure. T4 must include split/merged token cases and request interleaving.
- A geometric energy percentage is not a speedup percentage. Use matching static/dynamic/repeat endpoints for latency-retention claims, as corrected in wmech.md. Keep the LoRA mechanism's waived output checks visible.
- The MSE-versus-AUF interpretation remains a hypothesis supported or weakened by observations. Teacher supervision, coverage, optimizer, initialization and data distribution differ; no existing probe proves that loss choice alone explains the result.

## 10. Final Phase 2 paper contents and execution order

| Paper item | Evidence / intended result | Status |
|---|---|---|
| Five-map method and exact losses | Frozen fusion/body; foldable maps; MSE and token-objective definitions | Available |
| T1 recipe/architecture/refinement comparison | Our completed studies, including negative outcomes and fit costs | Measurements complete; final presentation must retain recipe differences |
| T1 size/coverage selection | Three completed 25% cells plus original 50%/100% results | Complete; 16k/25% approved |
| Supplementary Appendix J | Independently trained five-map T1 result; disclose sampling, batching and backend differences | Included in supplementary manuscript |
| T1 concurrency curve | Chosen checkpoint, all four datasets, clients1/8/16/32 | **Non-AR complete:**32 method cells; all16 native/mapped comparisons exact128/128. AR deferred |
| T2–T4 transfer table at 16 clients | Same chosen five-map recipe, all four datasets | **T2–T4 non-AR complete**, with T3 validity qualification. AR deferred |
| Mechanistic explanation | Our existing T1 diagnostics/interventions, completed identity/LR retry, plus explicitly scoped LoRA mechanism | Measurements available; tie claims to measured acceptance/timing |
| Full appendix and reproducibility tables | Relevant completed own controls; actual budgets, validity, negative results | Included in compiled manuscript |

Order: **recipe frozen → audit/cache preparation and train T2–T4 while validating and measuring T1 serving → run T2–T4 16-client evaluations → write final tables and separately labeled Appendix J supplement.** T1 serving need not wait for all T2–T4 preparation, but every job remains within the shared GPU and cost limits. Price remaining generation, extraction, fitting and serving separately after the choice; the previous smaller deployment estimate no longer applies.

The current paper PDF still contains material selected under the previous plan. Its direct-map/friend-result sections must be removed or replaced during the next paper revision; this plan edit does not claim that the PDF has already been brought into scope. Do not publish its old mixed-architecture selection as the new five-map-only study.

## 11. Prepared execution package — 15 September

[Execution package](experiments/dflash_phase2_final_20260915/README.md) contains the revised T1 1/8/16/32 and T2–T4 16-client manifest (80 cells;10,240 requests), per-pair stage scripts, original ordered training prompts, generation/capture/fit/export, Transformers standalone, vLLM serving and audits. Code preparation does not mean GPU runtime validation is complete. No jobs were submitted during preparation. T4 coverage is explicitly over eligible shared-prefix endpoints; see the package contract.

## Execution priority — 15 September

User authorizes launch and monitoring: T1 first; then T2–T4 mapped/native experiments, with full AR timing baselines last. Small AR correctness references are still used by validation. T3 has no native drafter, so its historical Transformers AR ratio is reported descriptively; concurrent AR remains deferred. Owned job IDs and actual charged usage are recorded separately; no other agent/user jobs may be stopped.

### Latest execution instruction

All full AR timing jobs remain deferred. T1–T3 requested non-AR runs and their documented audits are complete; T1 native/mapped serving agrees128/128 per cell, T2 agrees128/128 per task in both backends, and T3 retains its explicitly documented Transformers AR disagreement. T4 mapped serving validation and full evaluation remain. No unverified result is a passed correctness certificate.
