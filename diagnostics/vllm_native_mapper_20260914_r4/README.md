# Native versus five-map vLLM diagnostic

One L40S, sequential native/mapped, same Qwen3-4B GSM8K target LoRA, greedy sampling, six fixed prompts (including two prior diagnostic IDs), 512 output-token cap. Compilation and warmup excluded from per-request timing. Both returned token IDs and finish reasons must match. Existing V1 model runner and safe embedding/head weight-sharing integration retained; no verifier modification.

| Profile | Exact matches | Native mean tok/s | Mapped mean tok/s | Native throughput retained | Mapped throughput retained |
|---|---:|---:|---:|---:|---:|
| optimized | 2/6 | 252.12 | 327.63 | 100.00% | 100.00% |
| fixed_graph | 3/6 | 233.59 | 274.09 | 92.65% | 83.66% |
| invariant_compiled | 6/6 | 122.68 | 146.21 | 48.66% | 44.63% |

Passing small-sample setting: VLLM_BATCH_INVARIANT=1; compilation mode 3; custom_ops=[all]; async_scheduling=False; FLASH_ATTN; default CUDA graph selection. Resolved configs are saved in each raw JSON.

This setting misses the >=90% throughput-retention screen. Timing comparisons against differing baseline outputs are descriptive, not equal-work estimates. Six bounded prompts do not certify all prompts, full-length generation, other adapters, or concurrent serving. The fixed-graph and optimized disagreements are retained in comparison.json. No passing near-peak setting has been established.
