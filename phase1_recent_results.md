# Completed late experiments: Phase 1

These additions retain the original measured settings and do not replace earlier timing passes. All benchmark rows are complete 128-prompt cohorts. Mean TPS averages request rates; pooled TPS divides total tokens by summed generation time. Acceptance pools emitted lengths over verification steps, including the bonus token. Fit times exclude collection and evaluation.

## Small-data AUF scaling

Five identity-initialized maps, one epoch, LR 1e-4, 32 response anchors, global batch eight, seed 42. Nested saved subsets use the original Transformers caps (GSM8K/NanoCoder 2,048; KiCad 8,192). Native controls are 127.13, 150.21 and 163.34 TPS respectively. The fifteen fits complement the existing 4k--16k presentation and anchor-budget study; examples and optimization steps change together.

| Domain/task | Examples | Fit time (s) | Evaluated | TPS | Gain vs native | Mean accepted length | Mean output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| math | 16 | 1.6 | 128/128 | 142.83 | +12.35% | 4.91 | 152.76 |
| math | 128 | 5.9 | 128/128 | 160.54 | +26.28% | 5.36 | 152.76 |
| math | 512 | 19.9 | 128/128 | 168.46 | +32.51% | 5.66 | 152.76 |
| math | 1,024 | 39.0 | 128/128 | 175.36 | +37.94% | 5.72 | 152.76 |
| math | 2,048 | 78.2 | 128/128 | 178.58 | +40.47% | 5.87 | 152.76 |
| kicad | 16 | 2.3 | 128/128 | 176.91 | +8.31% | 6.42 | 5040.14 |
| kicad | 128 | 11.3 | 128/128 | 207.30 | +26.91% | 7.55 | 5040.14 |
| kicad | 512 | 37.7 | 128/128 | 236.12 | +44.56% | 8.58 | 5040.14 |
| kicad | 1,024 | 85.2 | 128/128 | 262.02 | +60.42% | 9.27 | 5040.14 |
| kicad | 2,048 | 163.7 | 128/128 | 290.60 | +77.91% | 10.27 | 5040.14 |
| nanocoder | 16 | 1.8 | 128/128 | 151.60 | +0.93% | 5.12 | 217.69 |
| nanocoder | 128 | 6.1 | 128/128 | 152.57 | +1.58% | 5.17 | 217.69 |
| nanocoder | 512 | 20.4 | 128/128 | 159.15 | +5.95% | 5.30 | 217.69 |
| nanocoder | 1,024 | 40.4 | 128/128 | 157.87 | +5.10% | 5.37 | 217.69 |
| nanocoder | 2,048 | 80.2 | 128/128 | 162.89 | +8.44% | 5.44 | 217.69 |

## EAGLE AUF: completed three-domain extension

Three identity-initialized 2,560-square maps (19,660,800 parameters) precede frozen fusion and are folded into it at export. Targets retain their domain LoRA. Fits use 4,096 cached examples, one epoch, 512 updates, global batch eight, LR 1e-4, 5% warmup/cosine decay, seed 42, and up to 32 anchors with eight recurrent predictions each. This custom recurrent AUF implementation includes the first incorrect prediction and masks subsequent positions. Unsupported reduced-head labels terminate the path without a CE term. Eight example-normalized losses are averaged per step. Frozen computation is BF16 and trainable maps are FP32. No MSE or positional decay is added. Evaluation uses Transformers, BF16, one L40S per stream, greedy nonthinking, tree budget 60/depth 7/top-k 10 and the original 2,048/8,192/2,048 caps. Saved EAGLE-native and AR controls are reused.

### Throughput

| Domain | Mean TPS | Pooled TPS | Avg acceptance length | vs native EAGLE | TPS gain vs native | vs saved AR | Cohort latency reduction vs native |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 120.35 | 118.46 | 5.6951 | 1.6906× | 69.06% | 3.8217× | 38.83% |
| NanoCoder | 119.30 | 117.70 | 5.6677 | 1.4588× | 45.88% | 3.7517× | 32.71% |
| KiCad | 151.86 | 150.13 | 7.3632 | 2.0570× | 105.70% | 4.9997× | 51.37% |
### Controls

| Domain | AR mean TPS | Native EAGLE TPS | AUF EAGLE TPS | Native acceptance | AUF acceptance | Acceptance increase |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 31.49 | 71.19 | 120.35 | 3.3466 | 5.6951 | 70.18% |
| NanoCoder | 31.80 | 81.77 | 119.30 | 3.8519 | 5.6677 | 47.14% |
| KiCad | 30.37 | 73.82 | 151.86 | 3.7944 | 7.3632 | 94.05% |
### Previous MSE comparison

| Domain | Previous MSE TPS | New AUF TPS | TPS gain vs MSE | MSE acceptance | AUF acceptance |
| --- | --- | --- | --- | --- | --- |
| GSM8K | 71.89 | 120.35 | 67.41% | 3.4287 | 5.6951 |
| NanoCoder | 75.34 | 119.30 | 58.35% | 3.7005 | 5.6677 |
| KiCad | 78.70 | 151.86 | 92.96% | 3.8532 | 7.3632 |
### Counts and latency

| Domain | Returned tokens | Upstream emitted-token counter | Verification steps | Summed latency (s) | Mean request (s) | Median request (s) | P95 request (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 19181 | 19181 | 3368 | 161.92 | 1.265 | 1.110 | 2.295 |
| NanoCoder | 27511 | 27511 | 4854 | 233.74 | 1.826 | 1.578 | 4.174 |
| KiCad | 628639 | 628639 | 85376 | 4187.31 | 32.713 | 32.562 | 57.942 |
### Fit diagnostics

| Domain | Trainable parameters | Fit seconds | Fit minutes | Fit GPU-hours | Last logged loss | Rank-0 supervised positions | Rank-0 out-of-head events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 19660800 | 163.92 | 2.732 | 0.0911 | 0.895063 | 261136 | 3003 |
| NanoCoder | 19660800 | 184.23 | 3.070 | 0.1023 | 0.866957 | 251000 | 6032 |
| KiCad | 19660800 | 1149.30 | 19.155 | 0.6385 | 0.145231 | 394676 | 12115 |

AUF versus the earlier MSE fit changes supervision and gradient paths; it is not a perfectly isolated scalar-loss comparison. The earlier MSE appendix remains a separately labeled negative comparison.

## Response-cap and precision checks

The same canonical 4,096-example, one-epoch AUF32 five-map checkpoints are reused. Only evaluation cap/precision changes; no retraining. Timing synchronizes the generation call and excludes model loading, warmup, subsequent CPU token conversion and text decoding. A response cap is a maximum, not a forced output length.

| Domain | Cap | Native TPS | AUF TPS | vs native | Native length | AUF length | AUF total seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| math | 2048 | 127.13 | 174.90 | 1.3758 | 4.4717 | 5.9917 | 119.00 |
| math | 8192 | 130.18 | 183.46 | 1.4093 | 4.4717 | 5.9917 | 113.52 |
| nanocoder | 2048 | 150.21 | 162.32 | 1.0807 | 5.1107 | 5.5494 | 181.80 |
| nanocoder | 8192 | 153.52 | 169.96 | 1.1071 | 5.1107 | 5.5494 | 173.55 |
| kicad | 2048 | 142.65 | 306.89 | 2.1514 | 4.8161 | 10.0582 | 836.86 |
| kicad | 8192 | 163.34 | 309.56 | 1.8952 | 5.9912 | 11.2587 | 2093.83 |

GSM8K and NanoCoder stop below 2,048 tokens (maxima 470 and 796). Their new cap-8,192 runs use four shards instead of eight; each request still uses one GPU. Acceptance is unchanged. TPS changes across separate timing passes are not evidence of a cap-induced acceleration. KiCad does reach the cap; its two cap settings are distinct workloads, and the measured gain is larger at 2,048.

### KiCad precision, 128 prompts and 8,192 cap

| Precision | Method | Mean TPS | Pooled TPS | Length | vs AR | vs native | Tokens | Total seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | ar | 38.42 | 38.32 | n/a | 1.0000 | 0.2352 | 635506 | 16584.86 |
| BF16 | native | 163.34 | 164.36 | 5.9912 | 4.2513 | 1.0000 | 645138 | 3925.08 |
| BF16 | maps_full | 309.56 | 308.11 | 11.2587 | 8.0571 | 1.8952 | 645138 | 2093.83 |
| FP32 | ar | 25.54 | 22.62 | n/a | 1.0000 | 0.2521 | 620332 | 27424.08 |
| FP32 | native | 101.31 | 96.31 | 5.8674 | 3.9659 | 1.0000 | 620332 | 6440.87 |
| FP32 | maps_full | 191.37 | 179.87 | 11.1088 | 7.4915 | 1.8890 | 620332 | 3448.80 |

All FP32 rows use the complete 128-prompt run, not the earlier small diagnostics. The checkpoint and adapted target are unchanged. Precision changes computation cost and can change greedy trajectories; timing alone is not a correctness test.

### KiCad publisher ERC scoring

Unchanged publisher ERC v2 at revision ba1878e0777bf02c22bcef1c3e9b79095181d455 scores the saved BF16, cap-8,192 outputs. ERC is a netlist structural/electrical-rule heuristic, not task-level functional correctness or a human semantic audit. Threshold counts and the verifier valid flag measure different properties.

| Method | N | Mean ERC | ERC > 0.7 | ERC > 0.4 | Valid | Cap stops |
| --- | --- | --- | --- | --- | --- | --- |
| ar | 128 | 0.4102 | 29 | 56 | 58 | 18 |
| native | 128 | 0.4015 | 29 | 51 | 55 | 22 |
| maps_full | 128 | 0.4015 | 29 | 51 | 55 | 22 |

Interrupted 32k retries and partial KiCad intervention cohorts are not presented as completed benchmarks. The stopped-probe inventory remains separate.
