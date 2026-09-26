# T2/T4 matched-domain robustness

This extension repeats the canonical same-domain T2 and T4 five-map MSE fit
on training-subset seeds 20260923 and 20260924 and combines them with the
original 20260922 checkpoint. Each fit uses 16,384 target-generated
trajectories, deterministic 25% prompt and 25% response-position coverage,
three epochs, global batch 8 on two L40S GPUs, AdamW at peak learning rate
$10^{-3}$, 5% linear warmup followed by cosine decay, and the final checkpoint.
The fixed 128-prompt evaluation cohorts are disjoint from fitting data.

Evaluation uses Transformers BF16 SDPA, greedy decoding, seed 42, natural EOS,
and a 2,048-token output cap. Each checkpoint has three complete timing passes.
The CUDA-synchronized timer includes prefill, drafting, verification, and the
live T4 tokenizer bridge. Loading, warmup, prompt construction, and CPU output
conversion are excluded. The reported uncertainty is the sample standard
deviation across the three checkpoint means, after averaging the three timing
passes within each checkpoint.

T2 Chat uses the two new-boundary native passes, 104.2684 and 103.7992 tokens/s
(mean 104.0338), as its denominator. The older 95.3405-token/s pass is retained
only as historical timing-boundary provenance and is not used in the results
below.

| Pair / workload | Checkpoint TPS: 20260922 / 20260923 / 20260924 | Mean request TPS $\pm$ subset SD | $\times$ native | Mean pooled TPS $\pm$ subset SD | Pooled $\times$ native | Mean acceptance |
|---|---:|---:|---:|---:|---:|---:|
| T2 / CodeAlpaca | 156.811 / 153.141 / 155.266 | 155.073 $\pm$ 1.843 | 0.8941 | 142.072 $\pm$ 1.756 | 0.8887 | 4.9151 |
| T2 / Chat | 94.590 / 92.698 / 94.554 | 93.947 $\pm$ 1.082 | 0.9030 | 92.934 $\pm$ 1.110 | 0.9097 | 3.1892 |
| T4 / CodeAlpaca | 114.071 / 114.390 / 113.647 | 114.036 $\pm$ 0.373 | 0.7598 | 106.739 $\pm$ 0.320 | 0.7140 | 3.6767 |
| T4 / Chat | 77.092 / 77.686 / 77.083 | 77.287 $\pm$ 0.346 | 0.6652 | 77.506 $\pm$ 0.334 | 0.6538 | 2.7243 |

The machine-readable [robustness summary](../experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json)
uses the same schema as the T1 summary. It contains all 12 checkpoints, all 36
per-pass metric records, checkpoint-level means and sample standard deviations,
and no automated output disagreements across the three checkpoints or their
passes. The [summarizer](../experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/summarize_robustness.py)
reconstructs the file directly from the complete evaluation artifacts.
