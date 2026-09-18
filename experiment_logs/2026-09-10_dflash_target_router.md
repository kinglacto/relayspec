# Learned target-LoRA selection with matched DFlash adaptation

**Question and scope.** Can an automatic prompt router select a target LoRA and its matching fitted DFlash adaptation while retaining the drafting speed benefit? This is request-level hard top-1 expert selection. It does not mix target adapters within a token or switch target adapters during decoding. Target LoRAs and DFlash experts remain frozen.

**Models and deployment.** One shared BF16 Qwen3-4B and one original DFlash serve the existing GSM8K, KiCad and Rust LoRAs. The selected integer ID creates one upstream vLLM LoRARequest and drives the same request-indexed DFlash correction through the audited grouped Punica kernels. No global weight swap, extra target forward or client-provided target ID is used in learned mode. This is a custom front-end domain classifier and custom DFlash adapter integration around canonical vLLM serving; not an official vLLM learned-MoE implementation. [Upstream LoRA API](https://docs.vllm.ai/en/stable/features/lora/).

**Router data.** Use 4,096 saved training requests per domain (12,288 total), 128 held-out requests/domain. Inputs contain only user content: unwrapped GSM8K question, KiCad user request, or Rust user task. System messages, reference answers, domain IDs, response caps and teacher hidden states are excluded from router features. Labels are source-domain IDs. Train/eval exact-text overlap is zero. These are the existing task datasets and their formatted user requests, not a new diverse production-routing corpus. Source pins/hashes are in setup/protocol.json and the linked prior reports.

**Exact architecture and training loss.** Fit sklearn 1.5.2 word TF-IDF with lowercase, default two-or-more-character Unicode word tokens, unigrams+bigrams, min_df=2, max_features=32768, sublinear TF and L2 normalization. With training document frequency df_j and count c_j(x):

$$z_j(x)=\mathbf1[c_j>0](1+\log c_j)\left(1+\log\frac{1+N}{1+df_j}\right),\qquad \phi(x)=z(x)/\|z(x)\|_2.$$

For an all-zero feature vector take $\phi=0$. The router is $p(e\mid x)=\operatorname{softmax}(W\phi(x)+b)_e$, with $W\in\mathbb R^{3\times32768}$, $b\in\mathbb R^3$, and $e^*=\arg\max_e p(e\mid x)$. Canonical multinomial logistic regression minimizes

$$L=\frac1N\sum_{i=1}^N-\log p(d_i\mid x_i)+\frac{\|W\|_F^2}{2CN},\qquad C=1.$$

The intercept is unpenalized. This is **domain-label CE**, not token CE, rollout reward or target-quality distillation. L-BFGS, tolerance 1e-6, maximum 300 iterations, random_state=42, float64, one OpenBLAS/OMP CPU thread. Vocabulary/IDF are fitted on training data only. No dev selection or target/drafter fitting. Export sparse NumPy inference; canonical probabilities agree across all 12,672 train/eval requests to the recorded numerical tolerance.

Fit time **1.495 CPU seconds**, 38 optimizer iterations, 98,307 learned coefficients. Export maximum probability difference 4.44e-16. In-distribution routing accuracy **384/384 (128/128 per domain)**. Source classification does not establish that the selected expert has the best answer quality. Clear manual tasks select their expected domains; ambiguous and out-of-scope cases are preserved without invented labels. This closed-set router has no OOD detector or calibrated abstention policy.

**Target and prompt contract.** Select the expert before rendering its fixed system/user template. The resulting tokens match all 768 scheduled oracle prompts exactly. Use the pinned tokenizer with enable_thinking=False. The selected target stays fixed for the entire request, so its KV cache and verifier have one consistent target. In notation, the target distribution is P_e*(y_t|x,y_<t). The matched drafter uses the pre-existing correction below before its original RMSNorm:

$$u=F_0h+B^{draft}_{e^*}A^{draft}_{e^*}h+b^{draft}_{e^*}.$$

Math/KiCad retain the previously selected bias+fusion-r56; Rust retains fusion-r56 with zero bias. Alpha/rank=1. These expert fits are inherited; their parameters, training loss and costs are in the [steering](2026-09-09_dflash_steering.md) and [Rust](2026-09-09_dflash_coding_lora.md) reports. Target/drafter model revisions, target LoRA pins and grouped-kernel BF16 arithmetic inherit the [traffic study](2026-09-09_dflash_serving_traffic.md). setup/draft_selection.json and runtime_*.json pin the actual bank and installed vLLM source hashes.

**Benchmark.** Two repetitions of the same 384-request workload: 128/domain, 12 closed-loop concurrent clients, vLLM 0.28.0 on L40S, greedy temperature=0/top_p=1/top_k disabled, output caps 2048/8192/2048, context 16384, maximum 12 sequences and 8192 batched tokens, memory fraction 0.8, prefix caching off, batch-invariant synchronous scheduling, FLASH_ATTN, FULL CUDA graphs, one OMP/OpenBLAS thread. Each repetition runs all three policies on the same physical GPU; order reverses in repetition 1. Learned/native and learned/mapped both execute the router live. Explicit-ID/mapped receives the correct target ID and skips the classifier but performs the same prompt rendering. Router computation, tokenization, HTTP streaming, prefill/decode and workload drain are included in measured makespan. Per-request latency excludes waiting for a client semaphore slot.

Short mixed-adapter warmup may be followed by up to four full-workload warmup passes. Only the first zero-JIT pass is reported; warmup remains in allocation costs. Three fresh routed AR requests validate the reference contract. All 39 bounded outputs and all full outputs match their selected-target AR tokens and finish reasons. Because routing is correct on all 384 test inputs, those references are also the explicit-domain references. A routing error would be a separate quality/selection failure, not automatically a speculative-verification failure.

| Repeat / policy | tok/s | τ | Accepted/proposed % | p95 latency (s) | Router p50 / p95 (µs) | Render p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 0 / learned + native | 1149.59 | 5.2699 | 28.47 | 63.250 | 427.9 / 875.5 | 4.437 |
| 0 / learned + mapped | 1404.85 | 6.3647 | 35.76 | 48.433 | 436.4 / 905.1 | 4.789 |
| 0 / oracle + mapped | 1405.34 | 6.3647 | 35.76 | 48.459 | 5.2 / 5.9 | 4.560 |
| 1 / learned + native | 1160.98 | 5.2699 | 28.47 | 62.099 | 411.2 / 903.8 | 4.140 |
| 1 / learned + mapped | 1414.30 | 6.3647 | 35.76 | 48.519 | 423.7 / 906.8 | 4.683 |
| 1 / oracle + mapped | 1413.63 | 6.3647 | 35.76 | 48.577 | 5.1 / 5.6 | 4.626 |

| Repetition | Adapted / native with learned routing | Learned / explicit routing, adapted throughput |
|---|---:|---:|
| 0 | 1.2220× | 0.9997× |
| 1 | 1.2182× | 1.0005× |

**Main result.** With live target selection, the fitted DFlash bank delivers 1.218–1.222× the routed native drafter throughput. Automatic versus explicit target selection with the same adapted drafter gives 0.9997–1.0005× throughput. This demonstrates matched target/draft selection on this closed-set workload; it does not establish a new quality-aware target-MoE algorithm.

All **2,304** reported timed outputs agree exactly. τ=1+accepted draft tokens/verifier iterations, including the verifier token. Counters reconcile with per-position survival. Both repetitions are reported; two trials do not provide a precise hardware confidence interval. Near-unity learned/explicit throughput should be interpreted alongside directly measured routing time, not as proof that adding routing increases speed.

| Repeat / policy | Timed seconds | Workload warmup seconds | Allocated GiB |
|---|---:|---:|---:|
| 0 / learned + native | 629.4 | 629.0 | 34.459 |
| 0 / learned + mapped | 515.0 | 514.7 | 34.414 |
| 0 / oracle + mapped | 514.8 | 515.0 | 34.414 |
| 1 / learned + native | 623.2 | 622.8 | 34.459 |
| 1 / learned + mapped | 511.6 | 510.1 | 34.414 |
| 1 / oracle + mapped | 511.8 | 1020.4 | 34.414 |

**Interpretation limits.** This tests automatic selection within three known domains, not optimal expert assignment, mixed-domain token routing or improved target task quality. Equal request counts are strongly token-weighted toward long KiCad outputs; the prior traffic-composition study shows why its aggregate speedup cannot be generalized to every workload. Matching target IDs and draft IDs is deployment orchestration; this experiment alone is not a novelty claim for MoE routing.

**Reproduction.** prepare.py fixes source selection, train.py contains canonical fitting and export checks, router.py is the parity-checked sparse evaluator, contract.py renders after selection, and server.py couples the router to vLLM. batch_runtime.py and batch_worker.py link the existing shared grouped-kernel implementation. Immutable launch recipes and installed-source hashes are in setup/. Raw streamed outputs, routing decisions/probabilities, timings, JIT counters and reference checks are in measurements/. results/per_domain.csv provides p50/p95 TTFT, TPOT and latency, cap counts and token shares; acceptance_survival.csv provides per-position acceptance. Validation records include malformed/ambiguous input cases, canonical rendering and all numerical gates.

**Per-domain serving latency.** Values below show repetition 0 / repetition 1. Each domain contributes 128 requests; token share is fixed by the identical outputs. These are latencies within the mixed concurrent workload, not isolated-domain throughput benchmarks.

| Domain / learned policy | Output-token share | p95 latency (s) | p95 TTFT (s) | Median TPOT (ms) |
|---|---:|---:|---:|---:|
| math / native | 2.64% | 3.160 / 3.177 | 0.130 / 0.134 | 11.722 / 11.595 |
| math / mapped | 2.64% | 2.964 / 3.017 | 0.128 / 0.151 | 8.976 / 9.027 |
| kicad / native | 88.53% | 74.857 / 74.470 | 0.135 / 0.130 | 8.805 / 8.836 |
| kicad / mapped | 88.53% | 55.859 / 55.388 | 0.132 / 0.133 | 7.049 / 6.991 |
| rust / native | 8.83% | 17.858 / 17.761 | 0.160 / 0.156 | 21.556 / 21.564 |
| rust / mapped | 8.83% | 17.359 / 17.576 | 0.161 / 0.158 | 20.716 / 20.945 |

**Router diagnosis.** Training domain CE is 0.021301, regularizer 0.042487, total regularized objective 0.063788. The highest positive logit coefficients include the terms below; these are classifier coefficients, not causal explanations of target-model capability.

| Domain | Largest positive-logit features | Minimum test-domain probability |
|---|---|---:|
| math | how, of, many, how many, he, each | 0.910 |
| kicad | components, design, nets, electrical, the design, design has | 0.927 |
| rust | supplied, code, let, task, fn, data | 0.875 |

The router can exploit user-request formatting such as “supplied task data” and “electrical nets,” even after removing system messages and the Math wrapper. Its perfect held-out source-domain accuracy therefore does not establish robustness to arbitrary prompt wording or new domains. All diagnostics use the frozen fitted router; no test-dependent retraining or checkpoint selection occurs.

**Measured cost.** 2.1625 GPU-hours including warmup/startup/validation; peak 4 GPUs. Router fitting cost is the CPU time above. Existing target and drafter expert fits are not charged again. All jobs are terminal.
