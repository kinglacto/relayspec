# Five-W AUF data-size and anchor study

Completed: 24 configurations, 128 exact-reference evaluation prompts each (3,072/3,072 agreement checks).

Five trainable identity-initialized W matrices precede the frozen fusion blocks: z = sum_i F_i W_i h_i, followed by the original RMSNorm. All draft body/head/embedding weights remain frozen; F_i W_i folds into one native-shaped fusion at inference. 32,768,000 trainable parameters.

AUF: at each sampled block, let j* be the first greedy draft mismatch (or last eligible position if none). With eligibility mask m_j, support s_j = 1[j <= j*] is detached. L = sum_j m_j s_j CE(logits_j, target_j) / sum_j m_j s_j. Each microbatch is normalized separately, then averaged across accumulation steps and DDP ranks. First failure is included.

One epoch per manifest; global batch8, 512/1024/1536/2048 updates for4096/8192/12288/16384 presentations. AdamW lr1e-4, wd0, clipping1, seed42,5%warmup/cosine. Cached target-LoRA rollouts capped at4096 generated tokens; no new generation/extraction in this sweep. Requested anchors8/24/32/64/128 at4096 examples, and32anchors across all four sizes. Larger cells initialized afresh. Three existing4096×32cells reused. GSM8K uses4096cached unique prompts then repeats; KiCad uses up to15366unique then repeats to16384; NanoCoder supports16384unique. Exact manifest unique counts are in table.csv. This is a reduced two-axis study, not a full interaction grid.

vLLM, L40S, active domain target LoRA, greedy/nonthinking,128fixed prompts/domain; generation caps2048/8192/2048 for GSM8K/KiCad/NanoCoder. Two workers process disjoint64prompt shards with serial requests per worker. Startup/warmup excluded; raw per-request wall latency and exact output-token/finish agreement retained. Speedups use inherited same-domain native summed latencies. Acceptance is1+accepted draft tokens/verification iterations. Reported frontier is descriptive; no repeated-timing confidence claim.

| Domain | Presentations | Anchors | Speedup/native | Acceptance incl. bonus | Fit seconds | Fit GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| math | 4096 | 8 | 1.2637× | 5.7336 | 70.20 | 0.0390 |
| math | 4096 | 24 | 1.2977× | 5.8984 | 121.09 | 0.0673 |
| math | 4096 | 32 | 1.3172× | 5.9840 | 159.76 | 0.0888 |
| math | 4096 | 64 | 1.3208× | 6.0202 | 293.66 | 0.1631 |
| math | 4096 | 128 | 1.3282× | 6.0526 | 548.78 | 0.3049 |
| math | 8192 | 32 | 1.3368× | 6.0844 | 309.52 | 0.1720 |
| math | 12288 | 32 | 1.3411× | 6.1023 | 466.97 | 0.2594 |
| math | 16384 | 32 | 1.3505× | 6.1997 | 618.88 | 0.3438 |
| kicad | 4096 | 8 | 1.6671× | 9.9357 | 178.18 | 0.0990 |
| kicad | 4096 | 24 | 1.8505× | 11.0734 | 260.22 | 0.1446 |
| kicad | 4096 | 32 | 1.8815× | 11.2774 | 319.25 | 0.1774 |
| kicad | 4096 | 64 | 1.9501× | 11.6779 | 448.98 | 0.2494 |
| kicad | 4096 | 128 | 1.9850× | 11.9066 | 788.16 | 0.4379 |
| kicad | 8192 | 32 | 2.0121× | 12.0614 | 662.57 | 0.3681 |
| kicad | 12288 | 32 | 2.0705× | 12.4166 | 1034.44 | 0.5747 |
| kicad | 16384 | 32 | 2.0993× | 12.6120 | 1426.56 | 0.7925 |
| nanocoder | 4096 | 8 | 1.0407× | 5.2446 | 69.94 | 0.0389 |
| nanocoder | 4096 | 24 | 1.0783× | 5.4408 | 125.28 | 0.0696 |
| nanocoder | 4096 | 32 | 1.0872× | 5.4929 | 165.37 | 0.0919 |
| nanocoder | 4096 | 64 | 1.0894× | 5.4964 | 298.66 | 0.1659 |
| nanocoder | 4096 | 128 | 1.0969× | 5.5348 | 586.43 | 0.3258 |
| nanocoder | 8192 | 32 | 1.1013× | 5.5495 | 327.32 | 0.1818 |
| nanocoder | 12288 | 32 | 1.0974× | 5.5311 | 490.16 | 0.2723 |
| nanocoder | 16384 | 32 | 1.1128× | 5.6300 | 656.52 | 0.3647 |

Raw outputs, checkpoint paths, unique counts, optimizer steps and Pareto flags: `experiments/dflash_auf_scaling_20260912/results/{summary.json,table.csv}`. Plot PDFs in the same directory. Source cohort manifests and jobs recorded under setup. Negative/dominated cells retained. No claim of a validated scaling law or independent generalization from the repeatedly examined evaluation set.
