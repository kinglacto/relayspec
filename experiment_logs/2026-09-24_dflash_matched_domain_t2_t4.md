# T2/T4 matched-domain cross-transfer controls

## Purpose

The original cross-transfer mappers were fitted on NuminaMath-derived
trajectories and evaluated on Math, GSM8K, Code and Chat. This post-E2 control
asks whether fitting on the evaluation family closes the Code and Chat gaps
for the two reverse/cross-family transfers:

- **T2:** Qwen3-8B drafter to Qwen3-4B target;
- **T4:** Qwen3-4B drafter to Llama-3.1-8B-Instruct target.

It complements the earlier three-subset T1 matched-domain study. T2 and T4
use one fixed fitting cohort per domain, so their rows are timing-repeat
measurements rather than fitting-subset robustness estimates.

## Data and training

Code uses 16,384 CodeAlpaca fitting prompts. Chat uses 16,384 prompts from a
ShareGPT-derived UltraFeedback pool. Both fitting sets are disjoint from the
fixed 128-prompt heldout sets by source ID, normalized prompt hash and
tokenized prefix.

Each target generated its own saved continuation with BF16 vLLM, greedy
decoding, seed 42, a 4,096-response-token maximum, an 8,192-token context
limit, no prefix cache, up to 128 active sequences and an 8,192-token batch
budget. Transformers BF16 SDPA then teacher-forced the target and source
models over the saved target sequence. T2 uses identical Qwen token IDs. T4
uses the canonical exact shared-text-prefix alignment.

Five independent bias-free rectangular maps are placed before the frozen
DFlash fusion blocks. T2 maps have shape $4096\times2560$ and T4 maps have
shape $2560\times4096$, written output by input. Only the maps are fitted.
The loss is the equal-weight sum of normalized reconstruction error for each
of the five hidden streams and the normalized fused-context error:

$$
D(u,v)=\frac{\lVert u-v\rVert_2^2}{\lVert v\rVert_2^2+10^{-6}},
$$

$$
\mathcal L = \frac{1}{5}\sum_{i=1}^{5}
D(W_i h_i^{\mathrm{target}},h_i^{\mathrm{source}})
+D(\widehat c,c).
$$

The deterministic fitting set contains 25% of eligible prompt positions and
25% of eligible response positions, selected separately and fixed across
epochs. Each fit uses 16,384 examples, three epochs, 6,144 updates, global
batch 8 on two GPUs, AdamW with peak learning rate $10^{-3}$, zero weight
decay, betas $(0.9,0.999)$, epsilon $10^{-8}$, gradient clipping 1, 5% linear
warmup followed by cosine decay, and independent Xavier-uniform maps at seed
42. The final checkpoint is used without evaluation-based selection.

## Evaluation

Evaluation uses pinned Transformers DFlash, BF16, SDPA, greedy decoding,
seed 42, natural EOS and a 2,048-response-token maximum on one L40S. Every
mapped checkpoint receives three timing passes over the same 128 heldout
prompts. The CUDA-synchronized timer contains prefill, drafting,
verification and the live T4 tokenizer bridge; it excludes loading, prompt
construction, warmup and final CPU conversion. T2 Chat reuses the exact input-compatible AR control and the two new-boundary
native timing passes from E2; the other three cohorts use new one-pass
controls.

Request TPS is the arithmetic mean of each prompt's output tokens divided by
its generation time. Pooled TPS is total output tokens divided by total
generation time. Average acceptance is the pooled verifier convention,
$1+\text{accepted draft tokens}/\text{verification steps}$, including the
correction or bonus contribution.

## Results

| Pair / domain | Mapped request TPS | $\times$ native | $\times$ AR | Mapped pooled TPS | $\times$ native pooled | Avg acceptance | Native acceptance | Cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T2 / CodeAlpaca | 156.811 $\pm$ 2.409 | 0.9042 | 3.9394 | 143.772 $\pm$ 2.232 | 0.8994 | 4.9171 | 5.4102 | 1 / 128 |
| T2 / Chat | 94.590 $\pm$ 0.154 | 0.9092 | 2.3368 | 93.347 $\pm$ 0.156 | 0.9138 | 3.1905 | 3.3608 | 5 / 128 |
| T4 / CodeAlpaca | 114.071 $\pm$ 0.404 | 0.7600 | 2.7838 | 106.764 $\pm$ 0.373 | 0.7142 | 3.6729 | 4.9930 | 0 / 128 |
| T4 / Chat | 77.092 $\pm$ 0.174 | 0.6635 | 1.8867 | 77.279 $\pm$ 0.161 | 0.6519 | 2.7223 | 4.0137 | 3 / 128 |

The uncertainty is the sample standard deviation across three timing passes,
not across three fitted checkpoints.

| Pair / domain | Mapped request TPS passes | Native request TPS | AR request TPS | Output tokens, mapped/native | Mapped/native exact outputs |
|---|---|---:|---:|---:|---:|
| T2 / CodeAlpaca | 155.133, 155.727, 159.572 | 173.432 | 39.806 | 40,104 | 128 / 128 |
| T2 / Chat | 94.503, 94.768, 94.500 | 104.268, 103.799 (mean 104.034) | 40.479 | 91,021 | 128 / 128 |
| T4 / CodeAlpaca | 114.534, 113.890, 113.788 | 150.091 | 40.977 | 45,779 | 128 / 128 |
| T4 / Chat | 76.997, 77.293, 76.987 | 116.192 | 40.861 | 65,295 | 128 / 128 |

Same-domain fitting materially improves the previously cross-domain Code and
Chat ratios but does not make the mapped drafter equal to native except for
T2 Chat, where the remaining request-TPS gap is 9.08%. The T4 cross-family
gap remains large even with matched-domain fitting, so training-domain
mismatch is only one cause of the loss.

## Fit measurements

The loss values below are logged training minibatches, not heldout losses.

| Fit | Fit min | Fit GPU-h | First logged loss | Final logged loss |
|---|---:|---:|---:|---:|
| T2 / CodeAlpaca | 6.756 | 0.2252 | 5.28823 | 0.27001 |
| T2 / Chat | 11.468 | 0.3823 | 5.55152 | 0.39869 |
| T4 / CodeAlpaca | 6.461 | 0.2154 | 4.92968 | 0.36832 |
| T4 / Chat | 8.260 | 0.2753 | 4.61205 | 0.54915 |

## Validation and artifact status

Every full evaluation artifact has 128 complete rows. Mapped and native
outputs agree exactly for all 512 pair/domain prompts. All T4 shared-prefix
alignment caches passed complete exact audits. One T4 Chat target rollout was
only two tokens long and had no eligible aligned response endpoint. Its raw
record was preserved and quarantined, and the first pinned disjoint reserve
record replaced it after automated and manual review, leaving 16,384 unique
fitting records.

One T2 CodeAlpaca timing submission failed before measurement during
concurrent archive extraction. The clean replacement is the pass reported
above; the failed zero-second job contributes no result.

The machine-readable aggregate is
[`summary.json`](../experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json).
Code, manifests, release records and scheduler IDs are in
[`experiments/dflash_matched_domain_t2_t4_20260923`](../experiments/dflash_matched_domain_t2_t4_20260923/README.md).
