# Phase 2 preflight and readiness audit — 13 September 2026

**Small preflights completed; no full experiments launched.** Available execution paths work, with the numerical qualifications below. T2's training data, T3's native controls, and T4's tokenizer bridge remain blocked. These are validation results, not performance measurements for the paper.

Machine-readable coverage: [summary.json](summary.json). Raw scientific records are under [results/node08](results/node08/) and [results/node09](results/node09/). The separate full-run authorization and release receipts were **not** created.

## Coverage

| Transfer | Fit preflights | Export/inference checks | Probe checks | Full-run limitation |
|---|---:|---:|---:|---|
| T1: Qwen4B draft → Qwen8B target | **22/22 passed** | 22 configurations, 68 prompt checks | **14/14 passed** | Full Transformers cache extraction still needed |
| T2: Qwen8B draft → Qwen4B target | **5/5 pipeline checks passed** | 8 configurations, 40 prompt checks | Outside planned scope | Missing verified Qwen4B-generated training cohort |
| T3: Llama8B draft → Llama3B target | **13/13 available fits passed** | 15 configurations, 48 prompt checks | **14/14 passed** | No native Llama3B drafter found; two body128 fits and native control unavailable |
| T4: Qwen4B draft → Llama8B target | **Not released** | Archived bridge re-audited | Outside planned scope | Exact per-target-position AUF unsupported by that bridge |

The 40 tested fits cover every available architecture/loss combination, anchors8/24/32/64/128, and all three larger-example-count scheduler configurations. Each fit used **eight saved sequences and one optimizer update**, with two GPUs, global batch8 and the planned cell's initial learning rate. N8192/N12288/N16384 labels identify the production schedule being checked, not full training completed. The three larger-schedule exports also passed their additional three-prompt MATH checks.

For P4 the small probe suite exercises delta ranks1/2/32/128, radial/perpendicular decomposition, a hook control, fusion/random subspace removal, and restoration of each of the five branches. Both pairs were checked to cover their different widths; this does not expand the planned full T3 probe study. Preflight geometry used eight training examples and the one-update AUF checkpoint. The full three-loss geometry study has not run.

## Existing data reused

| Shared collection | Verified reuse/readiness |
|---|---|
| Qwen8B saved rollouts | **16,384 unique IDs and token sequences**, cap4096, no new generation; normalized manifest staged under our shared project directory |
| Llama3B saved rollouts | **4,096 unique IDs and token sequences**, cap4096, no new generation; same training prompt cohort as the Qwen collection's original subset |
| Four workload collections | MATH/GSM8K/LiveCodeBench/UltraFeedback-derived chat:128 confirmation,128 development and4 warmup prompts per task; stored family-specific token IDs preserved |
| New Qwen/Llama dense feature collections | Tensor schemas and capture code audited; these were produced by **vLLM**. They are not silently mixed into a Transformers reconstruction experiment |
| Older paired25% /192-token /512-example caches | Retained as provenance and reader references; not substituted for the matched dense,4096-cap training contract |
| T4 cross-full4096 | Saved paired-position and alignment schema audited; blocked bridge prevents declaring it ready for all three losses |

There were zero exact group-ID overlaps between either full T1/T3 training cohort and any of the four confirmation sets. This is not a claim of semantic or pretraining independence. See [cohort_audit.json](shared/cohort_audit.json).

Only **eight-example Transformers feature caches** were reconstructed for each available pair. Source/target prefills were outside fitting; no target transformer ran inside the optimizer loop. T2 borrowed eight Qwen8B trajectories strictly for tensor/optimizer/verifier validation, explicitly marked as such. They are **not** relabeled as a production Qwen4B training cohort.

Shared originals were left unchanged. Required Llama model files were copied into our node09 project; full feature collections were not duplicated. All ten Qwen model/draft weight shards matched their recorded upstream SHA256/ETag pins. Llama copied weights were content-hashed and associated with the shared generation/model provenance; this is distinguished from independently checking an upstream LFS hash.

## Numerical and prompt findings

**BF16 SDPA is not bitwise invariant to verification block shape.** The inference matrix had65/68 exact matches for T1,27/40 for T2,44/48 for T3. Every one of the20 first divergences was reproduced at the same accepted prefix and traced to target-logit argmax changes; maximum observed logit differences were0.25/0.25/0.140625 respectively. Several cases include an exact BF16 tie. Untouched native DFlash exhibits the same behavior. All per-case competing logits, token IDs and output traces are preserved in `T*_disagreements.json` and `T*_inference_matrix.json`.

For example, T1's native and transferred paths both changed one competing logit from34.75 to34.5 while the other stayed34.75. This explains the changed greedy token without changing the target weights/head. The verifier remains the pinned upstream implementation. **Do not claim universal AR token identity from these checks, or describe the observed finite-precision differences as exact numerical losslessness.** No slower invariant execution mode was silently substituted into the benchmark recipe.

Feature-capture checks confirmed the selected tensors exactly equal their block-output hooks at hidden-state offset+1. Changing future tokens while preserving tensor shape left all earlier selected features **bitwise identical** in both models for T1/T2/T3. Truncating the sequence changed numerical kernels and produced relative feature MSE from4.61e-5 to3.76e-4; the initial strict1e-5 comparison did not pass and is preserved separately. The same-shape future-token control establishes causality without hiding that numerical difference.

Prompt audit compared1,040 stored prompts per family. Qwen IDs match current tokenization exactly. Llama's template injects the current date; pinning its saved **11 Sep 2026** date reproduces all stored IDs. Evaluation now consumes saved prompt IDs directly, preserving the original contract. A Transformers5.16 `BatchEncoding` default was also handled explicitly with `return_dict=False` where token lists are needed.

## Serving and failure contracts

T1's actual vLLM AR/native/mapped services were exercised at **1/4/8/16/32 clients:15 configurations completed**. Each used4/4/8/16/32 measured requests respectively, cap64, with separate warmup; these are preflights, not the512-request production benchmark. Compilation mode3, CUDA graphs and the engine's supported default scheduling were exercised. All final checks recorded **zero JIT events during measurement** and emitted canonical acceptance counters for speculative methods.

The initial native/mapped c1 checks caught one JIT event. Their cold records remain under `validation_serving/cold/`; warmup was expanded to cover all disjoint warmup prompts/task lengths, and those checks were repeated successfully. They are not valid timing results or included as benchmark evidence.

The HTTP contract rejects nine malformed input/capacity cases with422, including empty IDs, negative/out-of-vocabulary IDs, booleans, noninteger IDs/caps and context overflow. A valid request has the intended streaming response contract. Evidence: node09's `validation_audit/http_contract.json`.

## T4 and native-control blockers

The co-author's **unchanged bridge audit algorithm** was executed against the archived bridge (SHA256 `3a5d3d37e0aa9915d34f950d99993246d0b63f6981223947c35c268e366006b4`), with only its file/import helpers adapted. It reproduced41,739 source tokens requiring multiple target tokens,19,667 target tokens absent from singleton support, and1,410 lookup/re-encoding mismatches. Target EOS also lacks singleton support. Thus the existing lookup cannot supply the exact target-position AUF distribution. A new agreed tokenizer/alignment contract is required; no guessed token-ID fallback or changed loss was introduced. See node09's `validation_audit/T4_bridge.json` and the archived [prior audit](shared/prior_bridge_report.json).

No native Llama3B DFlash checkpoint was found in the shared inventory or the searched [official DFlash collection](https://huggingface.co/collections/z-lab/dflash). A Llama8B drafter is not a native Llama3B baseline, and adding five maps to body128 would violate the agreed body-only control. Those two fits remain required but unavailable.

## Execution and next launch

Nodes08/09, pinned remote Torch2.13.0+cu129 / Transformers5.16.1 / vLLM0.28.0+cu129; at most8 assistant GPUs. Preflight allocations33907/33908 were released after all their compute steps completed; the enclosing sleep allocations consequently show cancellation, not experiment failure. Total allocated cost including the briefly auto-billed access reservation: **4.8564 GPU-hours**. No full training/evaluation jobs remain queued.

Production source/scripts, resolved T1/T3 asset contracts and fixed confirmation workloads are staged on nodes08/09. Full feature extraction remains unrun. Before launching, choose how to handle the three explicit blockers, grant full-run authorization, and issue component-specific release records that preserve these numerical qualifications. Preflight checkpoints stay under `validation_fits/`; they must never be used as fully trained paper checkpoints.

### Subsequent scope clarification

T3 does not require a native Llama3B drafter: the transferred Llama8B drafter is present and its available preflights passed. Only native/body-only comparator rows are unavailable. T2 generation was subsequently authorized and is running as job33939 on eight GPUs with a one-time vLLM backend exception; full transfer fits/evaluations remain unlaunched.
