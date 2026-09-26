# Matched-domain cross-transfer robustness

Status: complete. This file records the final three-subset, three-pass result.

## Fixed comparison

Only mapped DFlash is repeated. AR and native DFlash are reused from their
existing fixed-cohort measurements. Each mapped checkpoint uses:

- Qwen3-8B target, Qwen3-4B DFlash drafter, and five independent linear maps;
- 16,384 same-family fitting prompts selected without replacement;
- greedy BF16 target rollouts capped at 4,096 response tokens;
- paired Qwen3-8B/Qwen3-4B teacher-forced features;
- normalized reconstruction MSE on 25% of prompt and response positions;
- three epochs, global batch 8, AdamW at `1e-3`, 5% warmup and cosine decay;
- the final checkpoint, evaluated on the same disjoint 128-prompt cohort with
  Transformers BF16 SDPA, greedy decoding, and a 2,048-token response cap.

The three subset-selection seeds are `20260922`, `20260923`, and `20260924`.
Initialization, fit shuffling, target generation, and token-position sampling
remain at seed 42, so this study isolates fitting-corpus selection. Each
checkpoint receives three independent wall-clock timing passes. The saved
pass for `20260922` is reused as pass 0, followed by two new passes. Each new
checkpoint receives three new passes. No checkpoint is selected using the
evaluation results.

## Training-subset overlap

The source pools are finite, so the subset repeats overlap substantially.
This must be disclosed when interpreting the variance.

| Domain | Eligible pool | Subset size | Seeds | Pairwise intersections | Pairwise Jaccard | New union beyond seed 20260922 |
|---|---:|---:|---|---|---|---:|
| CodeAlpaca | 18,019 | 16,384 | 20260922/23/24 | 14,881; 14,902; 14,889 | 0.8319; 0.8341; 0.8328 | 1,622 |
| Chat | 19,350 | 16,384 | 20260922/23/24 | 13,878; 13,899; 13,878 | 0.7347; 0.7366; 0.7347 | 2,896 |

All train/evaluation source IDs, normalized prompt hashes, and Qwen/Llama
token hashes are disjoint. The same 128 evaluation prompts are deliberately
held fixed across checkpoints so between-seed differences are not confounded
with prompt-sampling differences.

## Results

Request TPS is the arithmetic mean of per-request output tokens divided by
synchronized generation time. Pooled TPS divides total output tokens by total
generation time. The two metrics are reported separately and never mixed.
Each checkpoint value below is the mean of three timing passes; the adjacent
SD is the sample SD across those passes. Native CodeAlpaca is the compatible
saved one-pass reference. Native Chat is the compatible saved three-pass
reference. Neither native control was rerun for this robustness extension.

### Individual checkpoints

| Domain | Fitting-subset seed | Request TPS mean ± timing SD | × native request TPS | Pooled TPS mean ± timing SD | × native pooled TPS | Average acceptance |
|---|---:|---:|---:|---:|---:|---:|
| CodeAlpaca | 20260922 | 150.802 ± 0.972 | 0.9349 | 134.296 ± 0.719 | 0.9457 | 4.9050 |
| CodeAlpaca | 20260923 | 150.424 ± 3.092 | 0.9325 | 133.881 ± 2.252 | 0.9427 | 4.8940 |
| CodeAlpaca | 20260924 | 150.692 ± 0.831 | 0.9342 | 134.124 ± 0.603 | 0.9444 | 4.9021 |
| Chat | 20260922 | 89.530 ± 0.981 | 0.9983 | 87.447 ± 0.748 | 0.9960 | 3.2353 |
| Chat | 20260923 | 88.488 ± 0.778 | 0.9867 | 86.694 ± 0.595 | 0.9874 | 3.2338 |
| Chat | 20260924 | 89.199 ± 0.190 | 0.9946 | 87.284 ± 0.131 | 0.9941 | 3.2301 |

Native CodeAlpaca is 161.310 request TPS, 142.013 pooled TPS, and 5.2747
average acceptance. Native Chat is 89.680 request TPS, 87.803 pooled TPS, and
3.3236 average acceptance.

### Three-checkpoint aggregate

The means below weight the three fitted checkpoints equally. “Checkpoint SD”
is the sample SD of the three checkpoint means, after averaging timing passes
inside each checkpoint. It therefore measures fitting-subset sensitivity plus
residual timing noise; the overlapping source pools make it a conservative
robustness diagnostic rather than three independent datasets.

| Domain | Request TPS mean ± checkpoint SD | × native request TPS | Pooled TPS mean ± checkpoint SD | × native pooled TPS | Acceptance mean ± checkpoint SD |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca | 150.639 ± 0.194 | 0.9338 | 134.100 ± 0.208 | 0.9443 | 4.9003 ± 0.0057 |
| Chat | 89.072 ± 0.533 | 0.9932 | 87.141 ± 0.396 | 0.9925 | 3.2330 ± 0.0027 |

All 2,304 full-evaluation trajectories agree exactly across checkpoint seeds
and timing passes: 2 domains × 3 checkpoints × 3 passes × 128 prompts. The
four new-checkpoint preflights also exactly matched the previously audited
original-checkpoint outputs and finish reasons. Thus fitting-corpus selection
changes acceptance and timing only slightly on these fixed greedy cohorts.

The result is domain dependent. Same-domain Chat mapping retains about 99.3%
of native request throughput, whereas same-domain CodeAlpaca retains about
93.4%. Matching the fitting domain therefore nearly closes the Chat gap but
does not eliminate the coding gap.

Authoritative machine-readable results are in
[`robustness_summary.json`](experiments/dflash_matched_domain_20260922/results/robustness_summary.json),
and the preflight audit is in
[`repeat_evaluation_preflight_audit.json`](experiments/dflash_matched_domain_20260922/validation/repeat_evaluation_preflight_audit.json).
