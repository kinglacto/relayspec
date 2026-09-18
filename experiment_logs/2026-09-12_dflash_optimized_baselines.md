# Optimized standalone AR / native DFlash

4/6 complete rows. Node09 L40S; same128prompts/domain, active target LoRA, one request/GPU, independent shards. No fitting.

Compilation mode3; batch invariance disabled; backend-selected async scheduling and CUDA graphs. Pinned environment/configuration and custom frozen draft-weight sharing correction documented in the study README. BF16 greedy non-thinking; response caps2048/8192/2048. Startup/compilation/warmup excluded; detected JIT replays logged. Throughput = total generated tokens / sum(request latency).

IMPORTANT: production settings are not bitwise invariant. Target-logit audits identified near-ties at initial divergent positions; preserve exact agreement and output lengths below. Throughput ratios are not fixed-output latency-reduction estimates. No proof of global peak performance or statistical uncertainty from one timing trial.

| Domain | Method | Old tok/s | New tok/s | Throughput ratio | Acceptance | Exact vs old | Training s |
|---|---|---:|---:|---:|---:|---:|---:|
| math | ar | 31.17 | 66.80 | 2.143× | None | 87/128 | 0 |
| math | native | 122.23 | 249.98 | 2.045× | 4.496919431279621 | 88/128 | 0 |
| nanocoder | ar | 31.15 | 67.32 | 2.161× | None | 59/128 | 0 |
| nanocoder | native | 139.21 | 286.69 | 2.059× | 5.1037438768369485 | 57/128 | 0 |

All output counts, summed times and pairwise exact agreement are in results/table.csv. Old AR source paths:
```json
{
  "math": "/home/yashas/spec_decode/experiments/dflash_workload_transfer_20260908/measurements/full_math_math_ar/ar.json",
  "kicad": "/home/yashas/spec_decode/experiments/dflash_kicad_auf_data_scale_20260910/setup/ar_kicad.json",
  "nanocoder": "/home/yashas/spec_decode/experiments/dflash_nanocoder_20260909/measurements/full_ar/ar.json"
}
```
Native denominators are the inherited controls recorded by the completed scaling study. Raw measurements and new resolved engine configuration remain in measurements/.
