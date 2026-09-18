# GSM8K Transformers BF16 execution comparison

All three profiles completed128prompts with AR and native DFlash. None achieved128/128exact AR/native token agreement. The small forced-SDPA-math successes did not generalize. No architecture sweep is released.

Identical GSM8K held-out cohort and active merged math target LoRA; native frozen drafter; pinned DFlash0.1.0 generation. BF16, greedy temperature0/top-p1/top-k0, thinking disabled,2048output-token cap, block16(native)/1(AR). L40S onnode08/node09; matching Torch2.13.0+cu129, Transformers5.16.1, PEFT0.20.0. Each AR/native shard shares its GPU and model object. Two training prompts warm each method for64tokens. No fitting.

Tokens/sec is total generated tokens divided by synchronized summed request wall time; startup/warmup excluded. Outputs differ, so throughput ratios are not fixed-output speedups or validated lossless comparisons. Eight one-GPU jobs32668–32675; SDPA/math split43/43/42, eager64/64. All128requests remain sequential within each worker.

| Profile | AR tok/s | Native tok/s | Exact agreement | 128/128? | Mean acceptance incl. bonus |
|---|---:|---:|---:|---|---:|
| sdpa | 39.12 | 127.86 | 98/128 | No | 4.4717 |
| sdpa_math | 31.24 | 104.54 | 86/128 | No | 4.4590 |
| eager | 31.96 | 114.06 | 79/128 | No | 4.4815 |

Raw token IDs, finish reasons, timings and acceptance lists are preserved in `experiments/dflash_transformers_20260912/measurements/*comparison*.json`; aggregate results in `results/gsm8k_comparison.json` and CSV. Unforced SDPA is the fastest tested Transformers profile; no global-optimum claim. No precision or tie-breaking modification was applied.
