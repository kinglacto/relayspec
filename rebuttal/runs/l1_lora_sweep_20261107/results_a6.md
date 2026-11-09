# L1 Amendment A6: drafter LoRA r128 (body_r128), test timing passes 1-2 (2026-11-10)

Passes 1-2: Slurm jobs 62739-62750, node08 (GPU as assigned by Slurm). Pass 0: the original L1 test campaign.
x native = mean mapped TPS over passes 0-2 / mean of the 3 same-campaign native passes (as A4). Dev-selected LR 1e-3.
Tau parity: every new pass reproduces its pass-0 pooled tau exactly (6/6 checkpoints, greedy).

| Checkpoint | tau | x native p0 / p1 / p2 |
|---|---:|---|
| math s43 | 6.087 | 1.383 / 1.336 / 1.370 |
| math s44 | 6.118 | 1.333 / 1.366 / 1.429 |
| kicad s43 | 11.478 | 2.400 / 2.312 / 2.271 |
| kicad s44 | 11.446 | 2.481 / 2.202 / 2.288 |
| nanocoder s43 | 5.546 | 1.115 / 1.082 / 1.056 |
| nanocoder s44 | 5.623 | 1.101 / 1.085 / 1.145 |

| body_r128 (36.7M) | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| pass 0 only (results.md) | 1.358 | 2.441 | 1.108 | 1.464 |
| 3 passes (A6) | 1.369 | 2.326 | 1.097 | 1.448 |
| maps_full, 3 passes (extended grid, as in the rebuttals) | 1.386 | 2.191 | 1.105 | 1.440 |

Caveat: passes ran on whichever node08 GPU Slurm assigned; a clock-limiting difference between L40S cards was reported by the user (2026-11-10), so cross-session throughput comparisons carry that uncertainty.
