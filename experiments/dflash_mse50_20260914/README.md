> **Stopped by user, 14 September.** Controller terminated and allocations 33992/33993 cancelled. No automatic resumption. All LoRA coverage results are complete: [coverage table](../dflash_mse100_20260914/results/lora_coverage.md). Current consolidated results: [Phase 2](../../phase2_results.md). Execution descriptions below record prior stages, not live jobs.

# MSE supervision at 50% coverage

Active scope: T1 MSE sweep and the three September 13 LoRA reconstruction reruns only (seven fits). T2/T3/T4 are paused and excluded from the controller. Original checkpoints and measurements remain intact.

The sole intended training-recipe change is the sampled token population: uniformly select `ceil(prompt_length / 2)` prompt positions and `ceil(response_length / 2)` response positions separately, without replacement. Include the final response position. Selection is deterministic per saved token hash and fixed across epochs. This changes both coverage and prompt supervision relative to the recent response-only samples; it is not a coverage-only comparison.

Reuse the exact saved target-generated token sequences, pinned teachers and layers. Phase 2 reuses its dense target features and teacher-forces the source model to obtain missing labels. LoRA replays both adapted and base teachers using the original reconstruction extractor and its pinned DFlash helper. No new decoding. Persist only paired selected positions in the new cache; preserve token identities and source contracts.

The objective is unchanged: mean relative squared reconstruction error across five layer vectors plus relative squared error after frozen fusion and RMSNorm. Average positions within an example, then examples equally. Learned matrices, initialization, learning rate, epochs, batch eight, two GPUs, accumulation, clipping, precision and final-checkpoint selection match each original fit. Linear maps fold into fusion for evaluation. No prompt-token CE is introduced.

| Family | Examples | Epochs | Learning rate | Distinct fits |
|---|---:|---:|---:|---:|
| T1 original five-W MSE | 4,096 | 1 | 0.0001 | 1 |
| T1 later MSE recipes | 4,096 / 8,192 / 16,384 | 3 | 0.001 | 3 |
| Math / KiCad / NanoCoder LoRA | 4,096 each | 1 | 0.0001 | 3 |


Evaluation retains each family's existing Transformers SDPA protocol, saved 128-prompt workloads and 2,048-token response cap. Reuse compatible AR/native measurements. Report both average per-request throughput and aggregate tokens/summed request time, speedup ratios and percentages, summed latency, average accepted length, fit time, extraction time and GPU-hours. Do not silently compare unlike throughput conventions. Evaluate new exports on a small reference cohort and inspect any disagreements before releasing the complete evaluation.

Validation records are kept beside this code. Each materially distinct teacher pair needs a reviewed extraction and training check before scaling. Old AUF/decay training and broader phases remain paused. Existing evaluations may finish. The new controller must count their GPU usage too.

T4 retains its original single-GPU batch-eight loop and BF16 context-forward autocast. Its tokenizers differ, so select `ceil(raw target-token count / 2)` positions per segment from **valid shared-prefix boundaries** using the archived alignment contract; fail if too few compatible boundaries exist. No feature interpolation or fabricated labels for unmatched boundaries.

Current GPU policy: up to **8 active GPUs**, four each in existing allocations 33960 (node08) and 33961 (node09), explicitly authorized on 14 September.
