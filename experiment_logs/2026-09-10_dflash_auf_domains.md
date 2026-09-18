# GSM8K and KiCad: accept-until-fail fusion adaptation

Standalone inference always uses Qwen3-4B with the corresponding target LoRA active. All 768 timed outputs match the fixed target AR token IDs and finish reasons exactly.


4096 cached active-target rollouts/domain, original 4096 response cap; no new decoding. Reuse dense five-layer features. Match the steering study uniform fusion-r56 baseline: native draft initialization, PEFT A random/B zero, seed42; 8 sampled block anchors/example, block16 (clean anchor plus15 labels), 3epochs,1536 updates, global batch8 over2 GPUs with2 accumulation steps, AdamW1e-4, betas .9/.999 eps1e-8 wd0, clip1,5% warmup cosine, final checkpoint. Only fusion factors train (860160 parameters, alpha/r=1). All other weights frozen. AUF weights CE through the first incorrect proposal inclusive with detached strict-prefix correctness; subsequent labels receive zero weight. Upstream sums chunk numerators/denominators within microbatch; DDP/accumulation averages microbatch losses as in the uniform reference. No dense anchor sweep: this matches the prior loss baseline, and differs from the larger dense NanoCoder recipe.

Canonical pinned SpecForge and the previously validated AUF formula implementation are reused. AUF is a custom formula adaptation, not author-released code. Gate audits support cases, gradients and folded export, cached input coverage and native/uniform/adapted target-token agreement before scale. No new target generation is authorized.

Fresh standalone vLLM comparisons: native, reused matched uniform fusion-r56, new AUF.128 fixed prompts/domain, greedy nonthinking, response cap2048 math and8192 KiCad; existing prompt contracts unchanged. Report sum-time native and uniform speedups, paired-prompt bootstrap intervals, tokens/s, tau=1+A/V, A/V, accepted/proposed and position survival, exact target IDs/finish reasons, training/allocation cost. Max4 assistant GPUs. Cross-domain effect sizes are not a matched comparison against NanoCoder's larger dense training.

Target/data provenance: Qwen/Qwen3-4B revision1cfa9a7208912126459214e8b04321603b3df60c; z-lab/Qwen3-4B-DFlash-b16 revisionb74e3a329c4d963783143b1e970d95b002be72bd. GSM8K target adapter witcheer/qwen3-4b-gsm8k-grpo revisionf52e1ed1b3accd404d37a9621db0536dd99bdfc5; openai/gsm8k revision740312add88f781978c0658806c59bc2815b9866, publisher prompt source816390766c9251cb0e8a1699b145ec56dd83bf67. Preserve the parent selected training/test messages and IDs.

KiCad target adapter AbijahKaj/qwen3-4b-kicad-netlist revisionba1878e0777bf02c22bcef1c3e9b79095181d455 (r64,alpha32). Dataset AbijahKaj/kicad-netlist-sft-dataset revision52ce8608c3c0fd2f1b6b68e93b8784b88bc92373: publisher tool-then-direct ordering, original template with thinking off, full-text <=8192 filter, 2% split seed42. Existing direct training prompts deduplicated and shuffled seed42; evaluation direct validation prompts shuffled20260908 after removing prompt overlap. Reuse the exact selected messages; generated active-target responses are CE labels, not the publisher assistant references. Source-repository and unknown target-training overlaps are not certified by mapper prompt disjointness.

Five target hidden layers use vLLM boundaries[2,10,18,26,34], concatenated width12800; original fusion maps to2560 before frozen RMSNorm. BF16 forward computation; FP32 trainable LoRA factors; folded BF16 exports. vLLM0.28.0 on L40S, temperature0/top_p1/top_k disabled/seed0, batch-invariant target computation, frozen-drafter embedding/head sharing and canonical target verification. The exact upstream source hashes are in setup/upstream.json.

Hardware policy: all measurements must use NVIDIA L40S; identical physical GPU UUIDs are not required. Preserve per-request GPU names/UUIDs for audit. Use complete128-prompt measurements for every condition.


For block labels y_j and logits p_j, w_j=stopgrad[prod_{i<j} 1(argmax p_i=y_i)], with clean anchors and padding excluded from loss and ignored in prefix correctness. The exact microbatch objective is L=sum_{b,j} m_{bj} w_{bj} (-log p_{bj}(y_{bj}))/sum_{b,j}m_{bj}w_{bj}. The first failure remains supervised. Uniform CE sets w=1.

AUF uses the same newly initialized fusion factors and anchor RNG schedule as the matched uniform fit; it does not continue that fitted uniform checkpoint. Dense feature storage does not mean dense loss supervision: eight sampled anchors are retained for a loss-only comparison.

| Domain / variant | tokens/s | × native [paired 95% CI] | × uniform [paired 95% CI] | τ | draft-only | accepted/proposed |
|---|---:|---:|---:|---:|---:|---:|
| math/native | 121.85 | 1.0000 [1.0000, 1.0000] | 0.8282 [0.8085, 0.8468] | 4.4771 | 3.4771 | 23.18% |
| math/uniform | 147.12 | 1.2074 [1.1809, 1.2368] | 1.0000 [1.0000, 1.0000] | 5.4482 | 4.4482 | 29.65% |
| math/auf | 152.18 | 1.2490 [1.2216, 1.2795] | 1.0344 [1.0229, 1.0460] | 5.6604 | 4.6604 | 31.07% |
| kicad/native | 159.37 | 1.0000 [1.0000, 1.0000] | 0.7896 [0.7826, 0.7970] | 5.9526 | 4.9526 | 33.02% |
| kicad/uniform | 201.83 | 1.2665 [1.2547, 1.2778] | 1.0000 [1.0000, 1.0000] | 7.5045 | 6.5045 | 43.36% |
| kicad/auf | 210.80 | 1.3227 [1.3067, 1.3382] | 1.0444 [1.0400, 1.0488] | 7.8209 | 6.8209 | 45.47% |

Speedups divide summed matched prompt request times. All retained measurements use NVIDIA L40S GPUs; physical cards may differ between conditions. Four workers rotate condition order. Timings exclude loading, warmup and detected first-use JIT; these costs persist in raw measurements. The 10,000 paired-prompt bootstrap samples quantify prompt uncertainty, not training-seed or hardware-repeat uncertainty. No AR timing is reused to imply a fresh speedup baseline.

Training and cached data:
- math: 544,585 cached response tokens across4,096 examples; endings {'stop': 4094, 'length': 2}. AUF training 3.41 minutes on2GPUs, 0.114 GPU-hours, 1536 updates. Eligible anchor labels and nonzero AUF labels differ; no full-token supervision count is claimed.
- kicad: 13,708,854 cached response tokens across4,096 examples; endings {'length': 2200, 'stop': 1896}. AUF training 8.93 minutes on2GPUs, 0.298 GPU-hours, 1536 updates. Eligible anchor labels and nonzero AUF labels differ; no full-token supervision count is claimed.

Pinned upstream SpecForge revision: `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. Exact cache paths, prior uniform training summaries and source SHA256s are in validation/cache.json; target prompt/token contracts and exact AR references are in setup/ar_math.json and setup/ar_kicad.json. Inputs retain the previous study's dataset split and adapter revisions; source metadata is copied into setup/inherited/. Data and fit initialization follow the [steering study](2026-09-09_dflash_steering.md).

Interpret this as two within-target loss comparisons. NanoCoder used more examples and dense block tiling, so these numbers do not isolate domain differences against NanoCoder. Quality of the target model itself is not measured by acceptance. No expanded generation or deployment is authorized by this experiment.

Raw per-request outputs, timing and counters: measurements/. Position survival and compact tables: results/. Frozen-target verification is unchanged; AUF affects only training.

Total allocated GPU-hours including checks and evaluation: 1.5619444444444444.
