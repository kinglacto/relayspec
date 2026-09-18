# AUF and decaying-CE data/anchor scaling

All96 cells have completed training and128-prompt Transformers evaluation. This is an empirical trade-off study: two intersecting sweeps, not a fitted or validated scaling law. Full results, including weaker settings, are in [scaling.md](../scaling.md).

## Intervention and training

For each active Qwen3-4B target LoRA (GSM8K, KiCad, NanoCoder), reuse its frozen target-generated response IDs and hidden-state cache. The target is always the adapted model. Each example includes its full prompt and up-to4096 generated response tokens. No target decoding or feature extraction was repeated for this sweep.

The five-W mapper has five independent2560×2560 matrices, initialized to identity, with frozen native fusion blocks Fᵢ and a frozen drafter:

\[
z=\sum_{i=1}^{5}F_iW_ih_i,\qquad G=[F_1W_1|\cdots|F_5W_5].
\]

It trains32,768,000 parameters. Export folds the matrices into the existing fusion weight G, so inference adds no separate mapper GEMM. The comparator is ordinary body LoRA r128, alpha256, dropout0 on q/k/v/o and gate/up/down projections in all five draft transformer blocks, excluding fusion:36,700,160 trainable parameters. Its adapters are merged for standalone inference. The backbone, embedding, and head remain frozen during both fits.

At4096 example presentations, vary requested anchors in{8,24,32,64,128}; at32 anchors, vary presentations in{4096,8192,12288,16384}. Each fit starts independently from the native drafter and runs one epoch over the specified cohort. GSM8K repeats after exhausting its compatible4096 unique cached questions; KiCad repeats only beyond15366 unique cached examples; NanoCoder has enough unique cached examples. These are not all unique-data scaling points.

Training uses canonical SpecForge DFlash block construction (block16, response masks, masked draft inputs), with cached target context. Anchors sample draft blocks; they do not imply all-token dense supervision. Two GPUs each process microbatch2 with two accumulation steps: global batch8, giving512/1024/1536/2048 optimizer updates. AdamW uses peak LR1e-4, zero weight decay, gradient clipping1,5% warmup and cosine decay, seed42. Final checkpoints are evaluated. Trainable weights are FP32 over a BF16 frozen draft. Exact source hashes and realized history are retained in each fit summary.

## Losses

For block b and position j∈{0,…,15}, let mᵦⱼ be the canonical valid-response mask, yᵦⱼ the target token, and ℓᵦⱼ=−log qᵦⱼ(yᵦⱼ). Position0 is the anchor and excluded by the canonical mask. AUF includes the first wrong prediction and excludes later positions:

\[
s_{bj}=\operatorname{stopgrad}\left[\prod_{k<j}
\mathbf1\{m_{bk}=0\;\lor\;\arg\max_vq_{bk}(v)=y_{bk}\}\right],
\qquad
L_{\rm AUF}=\frac{\sum_{b,j}m_{bj}s_{bj}\ell_{bj}}{\sum_{b,j}m_{bj}s_{bj}}.
\]

This is our objective override on SpecForge, not upstream author-released AUF code. The comparison leaves the upstream DFlash objective intact with gamma7:

\[
w_j=\exp[-\max(j-1,0)/7],\qquad
L_{\rm decay}=\frac{\sum_{b,j}m_{bj}w_j\ell_{bj}}{\sum_{b,j}m_{bj}w_j}.
\]

The implementation aggregates additive numerator/denominator terms over its objective chunks; gradient accumulation follows the training script. There is no MSE or hidden-state alignment term in either fit.

## Measurement and results

Single-request BF16 greedy/nonthinking Transformers on L40S,128 held-out prompts/domain, generation caps2048/8192/2048. Primary TPS is the arithmetic mean of each request's output-token count divided by timed generation seconds. Native-relative gain is100( meanTPS / nativeMeanTPS −1). Acceptance includes the verifier bonus token. Initialization and warmup are outside request timing. Output-agreement and output-length validity checks were waived, so these measurements alone do not establish exact output equivalence.

The table below shows the highest observed mean TPS within each architecture/loss/domain group, not an independently selected optimum. Every cell remains in the full report. Intervals use2000 paired-prompt bootstrap draws, seed42; they do not measure run-to-run hardware noise.

| Domain | Loss | Architecture | Examples | Anchors | Gain vs native | 95% prompt CI | Fit min | GPU-hours |
|---|---|---|---:|---:|---:|---|---:|---:|
| GSM8K | AUF | Five W | 12288 | 32 | +46.98% | [42.45, 51.61]% | 7.78 | 0.2594 |
| GSM8K | AUF | Body r128 | 16384 | 32 | +49.16% | [44.97, 53.67]% | 10.81 | 0.3604 |
| GSM8K | Decaying CE | Five W | 16384 | 32 | +44.44% | [40.51, 48.66]% | 10.26 | 0.3421 |
| GSM8K | Decaying CE | Body r128 | 16384 | 32 | +41.05% | [36.96, 45.25]% | 10.85 | 0.3617 |
| KiCad | AUF | Five W | 16384 | 32 | +112.96% | [105.73, 119.92]% | 23.78 | 0.7925 |
| KiCad | AUF | Body r128 | 16384 | 32 | +113.11% | [106.27, 119.85]% | 23.35 | 0.7782 |
| KiCad | Decaying CE | Five W | 8192 | 32 | +112.42% | [105.57, 119.04]% | 10.64 | 0.3548 |
| KiCad | Decaying CE | Body r128 | 16384 | 32 | +115.97% | [108.66, 123.17]% | 23.46 | 0.7822 |
| NanoCoder | AUF | Five W | 8192 | 32 | +14.67% | [12.19, 17.24]% | 5.46 | 0.1818 |
| NanoCoder | AUF | Body r128 | 12288 | 32 | +15.55% | [13.06, 18.17]% | 8.49 | 0.2829 |
| NanoCoder | Decaying CE | Five W | 4096 | 64 | +11.31% | [8.84, 13.94]% | 4.94 | 0.1648 |
| NanoCoder | Decaying CE | Body r128 | 16384 | 32 | +14.37% | [11.99, 17.02]% | 11.16 | 0.3719 |

The five-W AUF results improve substantially with exposure on GSM8K and KiCad, while NanoCoder gains remain smaller and nonmonotonic. AUF does not universally dominate CE: KiCad's strongest observed CE body result exceeds its AUF counterpart, and mapper/body differences near the top are small. These observations support reporting domain-dependent trade-offs, not a universal superiority claim.

Fit time is per domain, not shared across the three targets. This sweep's marginal preparation cost equals fit cost because its caches already existed; historical cold-start generation/extraction is excluded, not assumed free. The paired-analysis artifact records summed request latency reduction, evaluation seconds/GPU-hours and prompt intervals for all96 cells. Cost plots retain dominated cells. Repeated measurements of close frontier candidates remain required before treating their ordering as stable.

## Reproduction artifacts

- AUF: `experiments/dflash_scaling_transformers_20260912/` (mapper fits referenced by `setup/mapper_manifest.json`).
- CE: `experiments/dflash_scaling_decay_20260913/`.
- Reused4096×32 evaluations: original Transformers AUF and `dflash_decay32_20260912` families.
- Raw128-request rows: each family's `measurements/`; optimizer/source provenance: `modules/**/summary.json`.
- Regenerate: `scripts/report_scaling.py`, `scripts/analyze_scaling.py`, `scripts/plot_scaling.py`, `scripts/report_scaling_experiment.py`.

## Realized sampled blocks

Counts below are exact from response-mask eligibility. Label presentations are expectations under uniform anchor sampling; actual sampled offsets and AUF retained-prefix counts were not logged. No unique-token coverage claim is made.

| Domain | Presentations | Requested anchors | Actual sampled blocks | Expected valid label presentations |
|---|---:|---:|---:|---:|
| math | 4096 | 8 | 32,768 | 460,842 |
| math | 4096 | 24 | 98,304 | 1,382,527 |
| math | 4096 | 32 | 131,072 | 1,843,370 |
| math | 4096 | 64 | 261,155 | 3,673,876 |
| math | 4096 | 128 | 445,763 | 6,299,483 |
| math | 8192 | 32 | 262,144 | 3,686,739 |
| math | 12288 | 32 | 393,216 | 5,530,109 |
| math | 16384 | 32 | 524,288 | 7,373,479 |
| kicad | 4096 | 8 | 32,768 | 490,285 |
| kicad | 4096 | 24 | 98,304 | 1,470,855 |
| kicad | 4096 | 32 | 131,072 | 1,961,141 |
| kicad | 4096 | 64 | 262,144 | 3,922,281 |
| kicad | 4096 | 128 | 524,288 | 7,844,562 |
| kicad | 8192 | 32 | 262,144 | 3,922,261 |
| kicad | 12288 | 32 | 393,216 | 5,883,365 |
| kicad | 16384 | 32 | 524,288 | 7,844,410 |
| nanocoder | 4096 | 8 | 32,721 | 466,040 |
| nanocoder | 4096 | 24 | 97,646 | 1,394,857 |
| nanocoder | 4096 | 32 | 129,821 | 1,856,461 |
| nanocoder | 4096 | 64 | 256,370 | 3,676,206 |
| nanocoder | 4096 | 128 | 481,903 | 6,940,656 |
| nanocoder | 8192 | 32 | 260,005 | 3,721,160 |
| nanocoder | 12288 | 32 | 390,068 | 5,581,518 |
| nanocoder | 16384 | 32 | 520,117 | 7,444,998 |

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
