# Same-domain cross-transfer robustness

## Question

Does the canonical Qwen3-8B to Qwen3-4B DFlash mapper remain stable when its
16,384 fitting prompts are resampled from the same family as the evaluation
workload? This control addresses two cases: CodeAlpaca fitting and evaluation,
and ShareGPT-derived Chat fitting and evaluation. It does not replace the
cross-domain result; it tests whether the remaining Code/Chat gap is caused by
fitting on NuminaMath.

## Fixed method

The target is Qwen3-8B and the frozen drafter is the released Qwen3-4B DFlash
model. Five independent bias-free rectangular maps transform the five selected
8B hidden streams before the frozen 4B DFlash fusion blocks. Only those maps
are fitted. Training uses normalized per-stream hidden reconstruction plus
normalized fused-context reconstruction MSE on a fixed 25% sample of prompt
and response positions. Each checkpoint uses 16,384 prompts, three epochs,
6,144 optimizer updates, global batch 8 on two GPUs, AdamW with peak LR 1e-3,
zero weight decay, gradient clipping 1, 5% warmup and cosine decay. The final
checkpoint is evaluated; no evaluation result selects a checkpoint.

Training target continuations are greedy BF16 vLLM rollouts with a 4,096-token
maximum. Paired Qwen3-8B and Qwen3-4B features are captured by teacher forcing
the identical saved token sequence through both models. Evaluation uses the
same disjoint 128-prompt cohort for every checkpoint, Transformers BF16 SDPA,
greedy decoding, and a 2,048-token maximum. Loading and warmup are excluded;
the synchronized generation timer includes prefill, drafting and verification.

The fitting-subset seeds are 20260922, 20260923 and 20260924. Optimizer,
shuffle, target-generation and feature-position seeds remain 42. Thus this is
a fitting-corpus-selection study, not an independent initialization study.
Every checkpoint receives three timing passes. The previously saved first
pass for seed 20260922 is reused; two additional passes complete that row.
AR and native DFlash are reused rather than rerun.

## Data overlap and validation

CodeAlpaca has 18,019 eligible fitting prompts; the three 16,384 subsets have
pairwise intersections 14,881/14,902/14,889 and Jaccard overlap
0.8319/0.8341/0.8328. Chat has 19,350 eligible prompts; intersections are
13,878/13,899/13,878 and Jaccard overlap 0.7347/0.7366/0.7347. Train and
evaluation source IDs, normalized prompt hashes and tokenized prefixes are
disjoint.

Representative collection and feature audits covered every material length
and termination type. All 64 representative full feature pairs passed ID,
position, width, finiteness and row-count checks. All four two-step fit
preflights produced finite losses and valid folded exports. All 32 evaluation
preflight trajectories exactly matched the previously audited original
checkpoint outputs and finish reasons. The full evaluation has zero output
disagreements across 2,304 records.

## Results

Request TPS is the mean of per-request output tokens divided by synchronized
generation seconds. Pooled TPS divides total tokens by total seconds. They are
kept separate.

| Domain | Seed | Request TPS ± timing SD | × native | Pooled TPS ± timing SD | × native | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| CodeAlpaca | 20260922 | 150.802 ± 0.972 | 0.9349 | 134.296 ± 0.719 | 0.9457 | 4.9050 |
| CodeAlpaca | 20260923 | 150.424 ± 3.092 | 0.9325 | 133.881 ± 2.252 | 0.9427 | 4.8940 |
| CodeAlpaca | 20260924 | 150.692 ± 0.831 | 0.9342 | 134.124 ± 0.603 | 0.9444 | 4.9021 |
| Chat | 20260922 | 89.530 ± 0.981 | 0.9983 | 87.447 ± 0.748 | 0.9960 | 3.2353 |
| Chat | 20260923 | 88.488 ± 0.778 | 0.9867 | 86.694 ± 0.595 | 0.9874 | 3.2338 |
| Chat | 20260924 | 89.199 ± 0.190 | 0.9946 | 87.284 ± 0.131 | 0.9941 | 3.2301 |

Native CodeAlpaca is 161.310 request TPS, 142.013 pooled TPS and 5.2747
acceptance from its compatible saved pass. Native Chat is 89.680 request TPS,
87.803 pooled TPS and 3.3236 acceptance from its compatible three-pass mean.

| Domain | Three-checkpoint request TPS ± SD | × native | Three-checkpoint pooled TPS ± SD | × native | Acceptance ± SD |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca | 150.639 ± 0.194 | 0.9338 | 134.100 ± 0.208 | 0.9443 | 4.9003 ± 0.0057 |
| Chat | 89.072 ± 0.533 | 0.9932 | 87.141 ± 0.396 | 0.9925 | 3.2330 ± 0.0027 |

Same-domain fitting nearly closes the Chat gap but not the CodeAlpaca gap.
The tiny across-checkpoint spread shows that this conclusion is insensitive to
the tested fitting-subset selections, subject to the substantial overlap of
the finite source pools. It does not establish robustness to initialization,
hardware, a new evaluation sample, or a different model family.

The complete tables, exact overlap disclosure and artifact links are in
[matched_domain_robustness.md](../matched_domain_robustness.md). The
machine-readable metrics are in
[`robustness_summary.json`](../experiments/dflash_matched_domain_20260922/results/robustness_summary.json).

## Scope and artifact status

This is a post-E2 **T1-only** extension and is not part of E2's 40-fit count.
It contributes six mapper fits and 18 mapped timing passes. Compatible AR and
native DFlash controls were reused. No T2 or T4 same-domain result was
completed, and canceled no-cache attempts are not included here.

Code, manifests, validation receipts, fitted-export metadata, raw evaluation
records, and the machine-readable aggregate live under
[`experiments/dflash_matched_domain_20260922`](../experiments/dflash_matched_domain_20260922/README.md).
The 23 September storage audit identified the completed feature tensors as
regenerable from preserved rollouts. After the final receipt/export and
active-job checks, the four T1 matched-domain `features/` directories were
deleted. Raw rollouts, manifests, fitted checkpoints, exports, results, and
validation evidence remain. Exact paths, sizes, file counts, and compressed
inventories are in
[`maintenance/cache_cleanup_20260923`](../maintenance/cache_cleanup_20260923/README.md).
