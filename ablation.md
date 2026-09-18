# Original standalone architecture × loss ablation

Updated 2026-09-13 13:30 UTC. **42/42 trained-variant evaluations complete; 0 required.** All six AR/native controls are complete.

Includes all seven architectures × two losses × three datasets. This is the original matched ablation: **4,096 training examples, 32 sampled anchors, one epoch**, same cached training data and response cap (4,096 tokens) within each dataset. Training-data/anchor scaling belongs to the separate scaling study.

**Evaluation:** Transformers, 128 held-out prompts per dataset, active target LoRA, greedy/non-thinking, BF16/default SDPA. Generation caps: GSM8K 2,048; KiCad 8,192; NanoCoder 2,048. Speedup uses the arithmetic mean of tokens/s per rollout: `100 × (mean_TPS_method / mean_TPS_native − 1)`. AR multipliers use matching-domain AR. Acceptance is produced tokens per verification step including the bonus token. Parameters are trainable adaptation parameters, not total model size. Fit time is measured training time, excluding data preparation and evaluation.

Completed rows are sorted by **descending speedup versus native within each dataset/loss group**. **Required** means no complete 128-prompt result is available; missing results are not zeros. No results from the earlier vLLM measurements are included.

## GSM8K

Controls: **AR 38.81 tokens/s; native DFlash 127.13 tokens/s (3.276× AR)**. Native acceptance: **4.472**. Both evaluated on 128 prompts; no adaptation fit.

### AUF

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five full W | Complete | **+37.58%** | 4.506× | 174.90 | 5.992 | 32,768,000 | 2.66 | 0.0888 |
| Body LoRA r128 | Complete | **+36.41%** | 4.468× | 173.42 | 5.937 | 36,700,160 | 2.72 | 0.0908 |
| Full fusion ΔF | Complete | **+32.36%** | 4.335× | 168.27 | 5.809 | 32,768,000 | 2.60 | 0.0868 |
| Joint 1-W | Complete | **+24.33%** | 4.072× | 158.06 | 5.064 | 163,840,000 | 3.41 | 0.1138 |
| Five BA r128 | Complete | **+3.24%** | 3.382× | 131.24 | 4.339 | 3,276,800 | 2.47 | 0.0822 |
| Five BA r56 | Complete | **-21.93%** | 2.557× | 99.26 | 3.213 | 1,433,600 | 2.54 | 0.0848 |
| Five BA r28 | Complete | **-43.06%** | 1.865× | 72.39 | 2.382 | 716,800 | 2.52 | 0.0839 |

### Decaying CE (γ = 7)

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five full W | Complete | **+36.84%** | 4.482× | 173.97 | 5.780 | 32,768,000 | 2.67 | 0.0890 |
| Body LoRA r128 | Complete | **+34.82%** | 4.416× | 171.40 | 5.754 | 36,700,160 | 2.71 | 0.0902 |
| Full fusion ΔF | Complete | **+32.49%** | 4.340× | 168.44 | 5.621 | 32,768,000 | 2.67 | 0.0891 |
| Joint 1-W | Complete | **+19.63%** | 3.919× | 152.08 | 4.987 | 163,840,000 | 3.39 | 0.1128 |
| Five BA r128 | Complete | **+0.45%** | 3.290× | 127.70 | 4.223 | 3,276,800 | 2.45 | 0.0818 |
| Five BA r56 | Complete | **-23.55%** | 2.504× | 97.19 | 3.104 | 1,433,600 | 2.45 | 0.0816 |
| Five BA r28 | Complete | **-44.59%** | 1.815× | 70.44 | 2.278 | 716,800 | 2.44 | 0.0814 |

## KiCad

Controls: **AR 38.42 tokens/s; native DFlash 163.34 tokens/s (4.251× AR)**. Native acceptance: **5.991**. Both evaluated on 128 prompts; no adaptation fit.

### AUF

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five full W | Complete | **+89.52%** | 8.057× | 309.56 | 11.259 | 32,768,000 | 5.32 | 0.1774 |
| Joint 1-W | Complete | **+88.43%** | 8.011× | 307.78 | 10.869 | 163,840,000 | 5.67 | 0.1892 |
| Body LoRA r128 | Complete | **+75.46%** | 7.459× | 286.59 | 10.495 | 36,700,160 | 5.17 | 0.1722 |
| Five BA r128 | Complete | **+58.37%** | 6.733× | 258.69 | 9.456 | 3,276,800 | 4.82 | 0.1607 |
| Full fusion ΔF | Complete | **+44.46%** | 6.142× | 235.96 | 8.777 | 32,768,000 | 5.08 | 0.1693 |
| Five BA r56 | Complete | **+35.13%** | 5.745× | 220.72 | 8.119 | 1,433,600 | 4.99 | 0.1662 |
| Five BA r28 | Complete | **+12.82%** | 4.796× | 184.28 | 6.618 | 716,800 | 5.18 | 0.1725 |

### Decaying CE (γ = 7)

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five full W | Complete | **+93.53%** | 8.227× | 316.11 | 11.375 | 32,768,000 | 6.44 | 0.2146 |
| Joint 1-W | Complete | **+88.70%** | 8.022× | 308.23 | 10.933 | 163,840,000 | 5.72 | 0.1906 |
| Body LoRA r128 | Complete | **+84.95%** | 7.863× | 302.10 | 10.875 | 36,700,160 | 5.63 | 0.1876 |
| Five BA r128 | Complete | **+62.91%** | 6.926× | 266.09 | 9.354 | 3,276,800 | 4.64 | 0.1548 |
| Full fusion ΔF | Complete | **+49.70%** | 6.364× | 244.52 | 8.901 | 32,768,000 | 6.00 | 0.1999 |
| Five BA r56 | Complete | **+39.34%** | 5.924× | 227.60 | 8.069 | 1,433,600 | 5.47 | 0.1822 |
| Five BA r28 | Complete | **+5.91%** | 4.503× | 172.99 | 6.412 | 716,800 | 5.65 | 0.1884 |

## NanoCoder

Controls: **AR 39.01 tokens/s; native DFlash 150.21 tokens/s (3.851× AR)**. Native acceptance: **5.111**. Both evaluated on 128 prompts; no adaptation fit.

### AUF

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Body LoRA r128 | Complete | **+9.82%** | 4.229× | 164.96 | 5.593 | 36,700,160 | 2.81 | 0.0938 |
| Full fusion ΔF | Complete | **+8.15%** | 4.165× | 162.45 | 5.542 | 32,768,000 | 2.76 | 0.0918 |
| Five full W | Complete | **+8.07%** | 4.161× | 162.32 | 5.549 | 32,768,000 | 2.76 | 0.0919 |
| Joint 1-W | Complete | **-7.05%** | 3.579× | 139.62 | 4.486 | 163,840,000 | 3.46 | 0.1153 |
| Five BA r128 | Complete | **-28.79%** | 2.742× | 106.96 | 3.387 | 3,276,800 | 2.59 | 0.0862 |
| Five BA r56 | Complete | **-49.32%** | 1.951× | 76.12 | 2.400 | 1,433,600 | 2.54 | 0.0848 |
| Five BA r28 | Complete | **-62.45%** | 1.446× | 56.40 | 1.833 | 716,800 | 2.61 | 0.0871 |

### Decaying CE (γ = 7)

| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Body LoRA r128 | Complete | **+8.65%** | 4.184× | 163.20 | 5.457 | 36,700,160 | 2.79 | 0.0930 |
| Full fusion ΔF | Complete | **+6.14%** | 4.087× | 159.43 | 5.384 | 32,768,000 | 2.70 | 0.0900 |
| Five full W | Complete | **+3.11%** | 3.971× | 154.88 | 5.362 | 32,768,000 | 2.79 | 0.0929 |
| Joint 1-W | Complete | **-8.68%** | 3.516× | 137.17 | 4.465 | 163,840,000 | 3.47 | 0.1156 |
| Five BA r128 | Complete | **-28.10%** | 2.769× | 108.00 | 3.302 | 3,276,800 | 2.53 | 0.0842 |
| Five BA r56 | Complete | **-51.38%** | 1.872× | 73.03 | 2.346 | 1,433,600 | 2.52 | 0.0840 |
| Five BA r28 | Complete | **-62.20%** | 1.455× | 56.77 | 1.818 | 716,800 | 2.52 | 0.0839 |

## LoRA MSE coverage results — completed 14 September

All fits use the same active LoRA target, 4,096 examples, one epoch, 512 updates, LR $10^{-4}$, and 32,768,000 trainable parameters. The 50% and 100% variants cover prompt **and** response positions. Evaluation is 128 prompts/domain with caps 2,048 / 8,192 / 2,048 for GSM8K / KiCad / NanoCoder. Acceptance includes the correction/bonus token. Fitting excludes feature extraction, setup, export and evaluation.

| Domain | Coverage | Mean tok/s | × native | Gain/native | Change/AUF | Observed × AR | Acceptance | Fit seconds | Fit GPU h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 50% | 128.54 | 1.0111 | +1.11% | -26.51% | 3.312 | 4.4665 | 24.00 | 0.0133 |
| math | 100% | 124.80 | 0.9817 | -1.83% | -28.65% | 3.215 | 4.4696 | 34.12 | 0.0190 |
| kicad | 50% | 194.45 | 1.1905 | +19.05% | -37.19% | 5.061 | 7.2083 | 181.75 | 0.1010 |
| kicad | 100% | 196.83 | 1.2050 | +20.50% | -36.42% | 5.123 | 7.2064 | 381.61 | 0.2120 |
| nanocoder | 50% | 146.78 | 0.9772 | -2.28% | -9.57% | 3.763 | 4.9573 | 29.13 | 0.0162 |
| nanocoder | 100% | 148.15 | 0.9863 | -1.37% | -8.73% | 3.798 | 4.9742 | 37.45 | 0.0208 |

Full coverage leaves acceptance almost unchanged relative to 50%. KiCad retains approximately 20% mean-throughput gain over native DFlash; GSM8K and NanoCoder remain near native performance. These are separate timing passes, so small differences do not establish a reliable coverage benefit. MSE100 and MSE50 produce identical outputs on all 128 prompts per domain (384 total); this is not an AR-equivalence certificate. AR ratios are descriptive timings. Comparisons with AUF also differ in feature backend and supervision structure, and do not isolate the loss alone.

Exact loss and recipe: [reconstruction report](experiment_logs/2026-09-13_dflash_reconstruction.md).

## Architecture and provenance notes

- **Five full W:** five separate 2,560 × 2,560 maps before frozen fusion; identity initialized, folded into fusion at inference.
- **Joint 1-W:** one 12,800 × 12,800 map on the concatenated five context vectors, before frozen fusion; identity initialized.
- **Full fusion ΔF:** a full additive matrix on fusion, not a BA factorization.
- **Five BA:** separate low-rank replacement maps at the indicated rank; distinct from a residual fusion LoRA.
- **Body LoRA r128:** attention/MLP adapters; fusion is excluded.
- **AUF:** existing detached strict-prefix supervision including the first failure. **Decaying CE:** upstream DFlash positional weighting with γ = 7; same 32-anchor recipe here.

Sources: [original AUF/controls](experiments/dflash_transformers_20260912/results/rerun_table.json), [decaying CE](experiments/dflash_decay32_20260912/results/table.json), [joint 1-W](experiments/dflash_jointw32_20260912/results/table.json). Regenerate with `python3 scripts/report_ablation.py` after collecting fresh results.
