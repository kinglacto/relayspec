# Training-data and anchor scaling

Updated 2026-09-13 04:34 UTC. **96/96 cells complete.** Missing cells remain Required; completed entries are full128-prompt evaluations.

Two architectures (five full W and body LoRA r128), two losses (AUF and upstream gamma7 positional decaying CE), three active target LoRAs. At4096 examples sweep anchors8/24/32/64/128; at32 anchors sweep examples4096/8192/12288/16384. This is two intersecting one-dimensional sweeps, not a full factorial scaling law. All cells use one epoch, global batch8, seed42, AdamW learning rate1e-4 and a4096-token training-response cap;512/1024/1536/2048 optimizer updates by example budget. Fits start independently; they are not continued checkpoints. The4096×32 cells reuse the matching original ablation fits and Transformer evaluations.

Examples denote presentations when the cached unique pool is smaller: GSM8K exhausts its compatible4096-question cache before repetition; KiCad exhausts its15366 unique cached examples before repetition at16384; NanoCoder has enough unique cached examples. Requested anchors are sampled blocks, not dense supervision of every position. Short responses can have fewer eligible blocks. Frozen-target feature caches are reused; fit time excludes their earlier generation/extraction costs. See the source experiment manifests and training summaries for realized supervision and provenance.

Evaluation uses Transformers on L40S, one request at a time, the same128 held-out prompts/domain, active target LoRA, greedy/nonthinking BF16, and generation caps2048/8192/2048 for GSM8K/KiCad/NanoCoder. Mean TPS is the arithmetic mean of per-rollout generated tokens divided by seconds. Native-relative gain is100×(mean TPS / native mean TPS−1); AR multiplier uses the same-domain AR mean. Acceptance is the recorded mean tokens per verification step, including bonus tokens. Output-agreement/length-validity checks were waived; no exact-equivalence claim follows from these timings. Results are exploratory, with repeated inspection of the same held-out cohort.

Fit time and GPU-hours are shown **per domain and per cell**, never pooled across adapters. Pareto membership is descriptive until close candidates receive repeated timing measurements. A faster mean alone is not evidence of a statistically distinct frontier.

## GSM8K

AR: 38.81 TPS; native DFlash: 127.13 TPS.

### AUF

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +34.85% | 4.417× | 171.43 | 5.797 | 32,768,000 | 1.17 | 0.0390 | Complete |
| Five W | 4096 | 24 | +37.13% | 4.492× | 174.33 | 5.924 | 32,768,000 | 2.02 | 0.0673 | Complete |
| Five W | 4096 | 32 | +37.58% | 4.506× | 174.90 | 5.992 | 32,768,000 | 2.66 | 0.0888 | Reused |
| Five W | 4096 | 64 | +38.00% | 4.520× | 175.44 | 6.044 | 32,768,000 | 4.89 | 0.1631 | Complete |
| Five W | 4096 | 128 | +43.47% | 4.699× | 182.39 | 6.112 | 32,768,000 | 9.15 | 0.3049 | Complete |
| Five W | 8192 | 32 | +40.88% | 4.615× | 179.11 | 6.065 | 32,768,000 | 5.16 | 0.1720 | Complete |
| Five W | 12288 | 32 | +46.98% | 4.814× | 186.85 | 6.134 | 32,768,000 | 7.78 | 0.2594 | Complete |
| Five W | 16384 | 32 | +44.95% | 4.748× | 184.28 | 6.198 | 32,768,000 | 10.31 | 0.3438 | Complete |
| Body r128 | 4096 | 8 | +37.88% | 4.516× | 175.29 | 5.877 | 36,700,160 | 1.32 | 0.0440 | Complete |
| Body r128 | 4096 | 24 | +40.16% | 4.591× | 178.19 | 5.922 | 36,700,160 | 2.17 | 0.0723 | Complete |
| Body r128 | 4096 | 32 | +36.41% | 4.468× | 173.42 | 5.937 | 36,700,160 | 2.72 | 0.0908 | Reused |
| Body r128 | 4096 | 64 | +40.14% | 4.590× | 178.17 | 5.990 | 36,700,160 | 5.14 | 0.1713 | Complete |
| Body r128 | 4096 | 128 | +40.57% | 4.604× | 178.70 | 6.014 | 36,700,160 | 9.70 | 0.3234 | Complete |
| Body r128 | 8192 | 32 | +41.19% | 4.625× | 179.50 | 6.051 | 36,700,160 | 5.39 | 0.1798 | Complete |
| Body r128 | 12288 | 32 | +44.96% | 4.748× | 184.29 | 6.159 | 36,700,160 | 8.10 | 0.2701 | Complete |
| Body r128 | 16384 | 32 | +49.16% | 4.886× | 189.62 | 6.175 | 36,700,160 | 10.81 | 0.3604 | Complete |

### Decaying CE

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +35.28% | 4.431× | 171.98 | 5.632 | 32,768,000 | 1.11 | 0.0369 | Complete |
| Five W | 4096 | 24 | +32.60% | 4.343× | 168.58 | 5.733 | 32,768,000 | 2.02 | 0.0675 | Complete |
| Five W | 4096 | 32 | +36.84% | 4.482× | 173.97 | 5.780 | 32,768,000 | 2.67 | 0.0890 | Reused |
| Five W | 4096 | 64 | +37.41% | 4.501× | 174.69 | 5.823 | 32,768,000 | 4.86 | 0.1621 | Complete |
| Five W | 4096 | 128 | +36.80% | 4.481× | 173.91 | 5.865 | 32,768,000 | 9.08 | 0.3027 | Complete |
| Five W | 8192 | 32 | +38.56% | 4.539× | 176.16 | 5.928 | 32,768,000 | 5.13 | 0.1709 | Complete |
| Five W | 12288 | 32 | +41.68% | 4.641× | 180.12 | 5.960 | 32,768,000 | 7.68 | 0.2559 | Complete |
| Five W | 16384 | 32 | +44.44% | 4.731× | 183.63 | 5.981 | 32,768,000 | 10.26 | 0.3421 | Complete |
| Body r128 | 4096 | 8 | +30.75% | 4.283× | 166.22 | 5.685 | 36,700,160 | 1.33 | 0.0443 | Complete |
| Body r128 | 4096 | 24 | +33.74% | 4.381× | 170.02 | 5.733 | 36,700,160 | 2.17 | 0.0725 | Complete |
| Body r128 | 4096 | 32 | +34.82% | 4.416× | 171.40 | 5.754 | 36,700,160 | 2.71 | 0.0902 | Reused |
| Body r128 | 4096 | 64 | +34.92% | 4.419× | 171.53 | 5.759 | 36,700,160 | 5.14 | 0.1712 | Complete |
| Body r128 | 4096 | 128 | +33.10% | 4.360× | 169.22 | 5.759 | 36,700,160 | 9.66 | 0.3220 | Complete |
| Body r128 | 8192 | 32 | +34.85% | 4.417× | 171.43 | 5.853 | 36,700,160 | 5.41 | 0.1803 | Complete |
| Body r128 | 12288 | 32 | +39.15% | 4.558× | 176.90 | 5.902 | 36,700,160 | 8.12 | 0.2708 | Complete |
| Body r128 | 16384 | 32 | +41.05% | 4.620× | 179.31 | 5.988 | 36,700,160 | 10.85 | 0.3617 | Complete |

## KiCad

AR: 38.42 TPS; native DFlash: 163.34 TPS.

### AUF

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +59.65% | 6.787× | 260.77 | 10.006 | 32,768,000 | 2.97 | 0.0990 | Complete |
| Five W | 4096 | 24 | +82.73% | 7.768× | 298.47 | 11.137 | 32,768,000 | 4.34 | 0.1446 | Complete |
| Five W | 4096 | 32 | +89.52% | 8.057× | 309.56 | 11.259 | 32,768,000 | 5.32 | 0.1774 | Reused |
| Five W | 4096 | 64 | +94.63% | 8.274× | 317.91 | 11.717 | 32,768,000 | 7.48 | 0.2494 | Complete |
| Five W | 4096 | 128 | +102.24% | 8.598× | 330.35 | 11.930 | 32,768,000 | 13.14 | 0.4379 | Complete |
| Five W | 8192 | 32 | +103.60% | 8.656× | 332.56 | 12.096 | 32,768,000 | 11.04 | 0.3681 | Complete |
| Five W | 12288 | 32 | +112.90% | 9.051× | 347.75 | 12.419 | 32,768,000 | 17.24 | 0.5747 | Complete |
| Five W | 16384 | 32 | +112.96% | 9.053× | 347.85 | 12.594 | 32,768,000 | 23.78 | 0.7925 | Complete |
| Body r128 | 4096 | 8 | +59.33% | 6.774× | 260.26 | 9.528 | 36,700,160 | 3.12 | 0.1041 | Complete |
| Body r128 | 4096 | 24 | +73.77% | 7.387× | 283.83 | 10.302 | 36,700,160 | 4.14 | 0.1382 | Complete |
| Body r128 | 4096 | 32 | +75.46% | 7.459× | 286.59 | 10.495 | 36,700,160 | 5.17 | 0.1722 | Reused |
| Body r128 | 4096 | 64 | +86.51% | 7.929× | 304.65 | 10.956 | 36,700,160 | 7.50 | 0.2500 | Complete |
| Body r128 | 4096 | 128 | +91.50% | 8.141× | 312.80 | 11.284 | 36,700,160 | 13.50 | 0.4502 | Complete |
| Body r128 | 8192 | 32 | +94.07% | 8.250× | 316.99 | 11.562 | 36,700,160 | 10.87 | 0.3625 | Complete |
| Body r128 | 12288 | 32 | +103.20% | 8.639× | 331.91 | 12.009 | 36,700,160 | 17.71 | 0.5903 | Complete |
| Body r128 | 16384 | 32 | +113.11% | 9.060× | 348.09 | 12.293 | 36,700,160 | 23.35 | 0.7782 | Complete |

### Decaying CE

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +68.77% | 7.175× | 275.67 | 10.169 | 32,768,000 | 3.51 | 0.1171 | Complete |
| Five W | 4096 | 24 | +95.66% | 8.318× | 319.59 | 11.189 | 32,768,000 | 4.28 | 0.1428 | Complete |
| Five W | 4096 | 32 | +93.53% | 8.227× | 316.11 | 11.375 | 32,768,000 | 6.44 | 0.2146 | Reused |
| Five W | 4096 | 64 | +103.96% | 8.671× | 333.15 | 11.737 | 32,768,000 | 7.38 | 0.2461 | Complete |
| Five W | 4096 | 128 | +107.91% | 8.839× | 339.61 | 12.033 | 32,768,000 | 12.96 | 0.4321 | Complete |
| Five W | 8192 | 32 | +112.42% | 9.031× | 346.97 | 12.118 | 32,768,000 | 10.64 | 0.3548 | Complete |
| Five W | 12288 | 32 | +105.50% | 8.736× | 335.66 | 12.366 | 32,768,000 | 17.31 | 0.5770 | Complete |
| Five W | 16384 | 32 | +110.64% | 8.955× | 344.07 | 12.594 | 32,768,000 | 23.38 | 0.7795 | Complete |
| Body r128 | 4096 | 8 | +67.66% | 7.128× | 273.86 | 9.896 | 36,700,160 | 3.30 | 0.1099 | Complete |
| Body r128 | 4096 | 24 | +80.95% | 7.693× | 295.57 | 10.684 | 36,700,160 | 4.34 | 0.1447 | Complete |
| Body r128 | 4096 | 32 | +84.95% | 7.863× | 302.10 | 10.875 | 36,700,160 | 5.63 | 0.1876 | Reused |
| Body r128 | 4096 | 64 | +91.73% | 8.151× | 313.17 | 11.271 | 36,700,160 | 7.60 | 0.2533 | Complete |
| Body r128 | 4096 | 128 | +98.95% | 8.458× | 324.97 | 11.496 | 36,700,160 | 13.70 | 0.4565 | Complete |
| Body r128 | 8192 | 32 | +101.34% | 8.559× | 328.87 | 11.716 | 36,700,160 | 10.99 | 0.3662 | Complete |
| Body r128 | 12288 | 32 | +109.36% | 8.901× | 341.97 | 12.096 | 36,700,160 | 17.10 | 0.5699 | Complete |
| Body r128 | 16384 | 32 | +115.97% | 9.181× | 352.76 | 12.366 | 36,700,160 | 23.46 | 0.7822 | Complete |

## NanoCoder

AR: 39.01 TPS; native DFlash: 150.21 TPS.

### AUF

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +4.70% | 4.032× | 157.26 | 5.331 | 32,768,000 | 1.17 | 0.0389 | Complete |
| Five W | 4096 | 24 | +10.36% | 4.249× | 165.76 | 5.517 | 32,768,000 | 2.09 | 0.0696 | Complete |
| Five W | 4096 | 32 | +8.07% | 4.161× | 162.32 | 5.549 | 32,768,000 | 2.76 | 0.0919 | Reused |
| Five W | 4096 | 64 | +12.65% | 4.338× | 169.21 | 5.587 | 32,768,000 | 4.98 | 0.1659 | Complete |
| Five W | 4096 | 128 | +12.70% | 4.340× | 169.28 | 5.625 | 32,768,000 | 9.77 | 0.3258 | Complete |
| Five W | 8192 | 32 | +14.67% | 4.416× | 172.25 | 5.605 | 32,768,000 | 5.46 | 0.1818 | Complete |
| Five W | 12288 | 32 | +11.40% | 4.290× | 167.33 | 5.607 | 32,768,000 | 8.17 | 0.2723 | Complete |
| Five W | 16384 | 32 | +13.10% | 4.355× | 169.88 | 5.672 | 32,768,000 | 10.94 | 0.3647 | Complete |
| Body r128 | 4096 | 8 | +9.15% | 4.203× | 163.94 | 5.493 | 36,700,160 | 1.37 | 0.0455 | Complete |
| Body r128 | 4096 | 24 | +11.33% | 4.287× | 167.22 | 5.567 | 36,700,160 | 2.24 | 0.0745 | Complete |
| Body r128 | 4096 | 32 | +9.82% | 4.229× | 164.96 | 5.593 | 36,700,160 | 2.81 | 0.0938 | Reused |
| Body r128 | 4096 | 64 | +12.29% | 4.324× | 168.67 | 5.602 | 36,700,160 | 5.21 | 0.1738 | Complete |
| Body r128 | 4096 | 128 | +10.39% | 4.251× | 165.81 | 5.628 | 36,700,160 | 10.34 | 0.3446 | Complete |
| Body r128 | 8192 | 32 | +14.79% | 4.420× | 172.42 | 5.700 | 36,700,160 | 5.65 | 0.1883 | Complete |
| Body r128 | 12288 | 32 | +15.55% | 4.450× | 173.57 | 5.699 | 36,700,160 | 8.49 | 0.2829 | Complete |
| Body r128 | 16384 | 32 | +11.55% | 4.296× | 167.56 | 5.742 | 36,700,160 | 11.31 | 0.3769 | Complete |

### Decaying CE

| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Five W | 4096 | 8 | +5.15% | 4.049× | 157.94 | 5.220 | 32,768,000 | 1.19 | 0.0398 | Complete |
| Five W | 4096 | 24 | +8.68% | 4.185× | 163.24 | 5.382 | 32,768,000 | 2.10 | 0.0699 | Complete |
| Five W | 4096 | 32 | +3.11% | 3.971× | 154.88 | 5.362 | 32,768,000 | 2.79 | 0.0929 | Reused |
| Five W | 4096 | 64 | +11.31% | 4.286× | 167.20 | 5.435 | 32,768,000 | 4.94 | 0.1648 | Complete |
| Five W | 4096 | 128 | +9.01% | 4.198× | 163.74 | 5.474 | 32,768,000 | 9.73 | 0.3243 | Complete |
| Five W | 8192 | 32 | +10.49% | 4.255× | 165.97 | 5.485 | 32,768,000 | 5.29 | 0.1763 | Complete |
| Five W | 12288 | 32 | +10.90% | 4.270× | 166.58 | 5.512 | 32,768,000 | 7.99 | 0.2664 | Complete |
| Five W | 16384 | 32 | +10.43% | 4.252× | 165.87 | 5.527 | 32,768,000 | 10.70 | 0.3567 | Complete |
| Body r128 | 4096 | 8 | +8.72% | 4.186× | 163.30 | 5.395 | 36,700,160 | 1.38 | 0.0461 | Complete |
| Body r128 | 4096 | 24 | +9.16% | 4.203× | 163.96 | 5.456 | 36,700,160 | 2.23 | 0.0744 | Complete |
| Body r128 | 4096 | 32 | +8.65% | 4.184× | 163.20 | 5.457 | 36,700,160 | 2.79 | 0.0930 | Reused |
| Body r128 | 4096 | 64 | +10.28% | 4.246× | 165.64 | 5.465 | 36,700,160 | 5.20 | 0.1735 | Complete |
| Body r128 | 4096 | 128 | +9.23% | 4.206× | 164.06 | 5.477 | 36,700,160 | 10.31 | 0.3437 | Complete |
| Body r128 | 8192 | 32 | +10.73% | 4.264× | 166.32 | 5.528 | 36,700,160 | 5.54 | 0.1847 | Complete |
| Body r128 | 12288 | 32 | +12.81% | 4.344× | 169.45 | 5.548 | 36,700,160 | 8.32 | 0.2772 | Complete |
| Body r128 | 16384 | 32 | +14.37% | 4.404× | 171.79 | 5.595 | 36,700,160 | 11.16 | 0.3719 | Complete |

## Artifacts

AUF source: `experiments/dflash_scaling_transformers_20260912/results/table.json`; CE source: `experiments/dflash_scaling_decay_20260913/results/table.json`. Raw per-request outputs and individual fit summaries are retained within each family.

AUF plots: [fit wall time](experiments/dflash_scaling_transformers_20260912/results/pareto_training_seconds.pdf), [fit GPU-hours](experiments/dflash_scaling_transformers_20260912/results/pareto_training_gpu_hours.pdf). Combined-loss plots: [fit wall time](experiments/dflash_scaling_decay_20260913/results/combined_training_seconds.pdf), [fit GPU-hours](experiments/dflash_scaling_decay_20260913/results/combined_training_gpu_hours.pdf). All96 cells are included. Paired-prompt intervals and evaluation costs: `experiments/dflash_scaling_decay_20260913/results/paired_analysis.json`. Latency/cost views: [wall time](experiments/dflash_scaling_decay_20260913/results/latency_training_seconds.pdf), [GPU-hours](experiments/dflash_scaling_decay_20260913/results/latency_training_gpu_hours.pdf). Marginal preparation reused existing caches; historical cold-start construction cost is excluded. Repeated timing confirmation remains separate.

## Repeated frontier timings

Same frozen checkpoints and128 prompts, native in each allocation; method order reverses in round1. No training repeated. Intervals are2,000 paired prompt bootstrap resamples (seed42), conditional on each timing round; they do not measure variation across machines or training seeds. Close rankings should not be interpreted as a reliable winner from one run.

| Domain | Method | Round | Mean TPS | Gain vs native | 95% paired interval | Original fit min |
|---|---|---:|---:|---:|---|---:|
| math | native | 0 | 132.72 | 0.00% | [0.00, 0.00]% | 0.00 |
| math | scale_maps_n12288_a32 | 0 | 194.57 | 46.60% | [42.27, 51.32]% | 7.78 |
| math | scale_body_n16384_a32 | 0 | 194.59 | 46.61% | [42.69, 50.99]% | 10.81 |
| math | scale_ce_maps_full_n16384_a32 | 0 | 187.78 | 41.48% | [37.93, 45.40]% | 10.26 |
| math | scale_ce_maps_full_n16384_a32 | 1 | 186.81 | 43.82% | [40.12, 47.80]% | 10.26 |
| math | scale_body_n16384_a32 | 1 | 190.22 | 46.46% | [42.50, 50.87]% | 10.81 |
| math | scale_maps_n12288_a32 | 1 | 190.62 | 46.76% | [42.35, 51.53]% | 7.78 |
| math | native | 1 | 129.88 | 0.00% | [0.00, 0.00]% | 0.00 |
| nanocoder | native | 0 | 155.97 | 0.00% | [0.00, 0.00]% | 0.00 |
| nanocoder | scale_maps_n8192_a32 | 0 | 177.22 | 13.62% | [11.36, 16.08]% | 5.46 |
| nanocoder | scale_body_n12288_a32 | 0 | 178.57 | 14.49% | [12.25, 16.89]% | 8.49 |
| nanocoder | scale_ce_body_r128_n16384_a32 | 0 | 173.13 | 11.00% | [8.74, 13.31]% | 11.16 |
| nanocoder | scale_ce_body_r128_n16384_a32 | 1 | 172.39 | 15.21% | [12.66, 17.77]% | 11.16 |
| nanocoder | scale_body_n12288_a32 | 1 | 174.99 | 16.95% | [14.54, 19.55]% | 8.49 |
| nanocoder | scale_maps_n8192_a32 | 1 | 170.42 | 13.89% | [11.64, 16.33]% | 5.46 |
| nanocoder | native | 1 | 149.63 | 0.00% | [0.00, 0.00]% | 0.00 |
