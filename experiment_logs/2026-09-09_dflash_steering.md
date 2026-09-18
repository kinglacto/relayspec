# Learned context steering versus fusion adaptation

This study tests whether the benefit of fusion adaptation can be obtained with a single learned context vector, and whether adding that vector to fusion LoRA helps further. Math and KiCad always use their own active target LoRAs.

**Architecture and loss.** The frozen DFlash drafter receives five target hidden states concatenated as $h∈ℝ^{12800}$. Its fusion matrix $F_0∈ℝ^{2560×12800}$ feeds the original frozen RMSNorm. The compared pre-normalization contexts are:

$$u_{native}=F_0h,\quad u_{mean}=F_0h+\mu,\quad u_{bias}=F_0h+b,$$
$$u_{fusion}=F_0h+BAh,\qquad u_{combined}=F_0h+BAh+b.$$

The direct bias has 2,560 trainable parameters. Fusion uses rank 56, alpha 56: A[56,12800], B[2560,56],860,160 parameters. Combined training has 862,720 parameters. Bias starts at zero; PEFT initializes A randomly and B to zero. All drafter body layers, normalization weights, embeddings and output head remain frozen.

$$L=-\frac{\sum_{a,j}m_{aj}\log p_\theta(y_{aj}\mid h,\text{masked block at anchor }a)}{\sum_{a,j}m_{aj}}.$$

This is uniform token CE from pinned SpecForge: eight random anchors/example,16-position blocks with the clean anchor excluded from loss and up to 15 response labels, no position decay. Each domain uses its existing 4,096 cached adapted-target rollouts/dense five-layer features, 4,096 response cap, 3 epochs / 1,536 updates, global batch 8 (2/GPU × 2 GPUs × 2 accumulation), seed 42, final checkpoint only. AdamW betas 0.9/0.999, epsilon1e-8, weight decay 0, clip 1, 5% warmup/cosine decay. Fusion factors use LR 1e-4; direct bias coordinates use LR 1e-2 in both bias-containing variants. This declared optimizer difference makes the experiment a practical architecture comparison, not a loss-only or identical-LR comparison.

Factors and bias are FP32; forward computation is BF16. Inference folds BA into the fusion weight and adds the FP32 bias before conversion to BF16 and original RMSNorm. The training-derived mean μ is calculated from the newly fitted fusion correction on the first example of 32 uniformly spaced training shards, averaging all prompt+response positions. It is never estimated from evaluation features. Mean calibration depends on the fusion fit and therefore does not have zero acquisition cost.

**Benchmark.** Same 128 held-out prompts/domain, nonthinking greedy vLLM 0.28.0 on L40S, temperature 0 / top_p 1, top-k disabled (resolved top_k=0), 15 draft proposals, audited batch-invariant target verification. Math response cap 2,048; KiCad 8,192. Disjoint prompt workers (count recorded in setup/eval_execution.json) rotate variant order; every prompt’s variants use the same worker. Timed intervals exclude startup/warmup. All 1,280 speculative outputs and finish reasons match their corresponding active-target AR exactly.

| Domain / variant | tok/s | × native | τ | Acceptance % | Fit seconds | Train GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| math/native | 122.49 | 1.0000 | 4.4771 | 23.18 | — | — |
| math/training_mean | 138.17 | 1.1281 | 5.0789 | 27.19 | 193.0 (parent fit) | 0.107 (reused) |
| math/bias | 129.70 | 1.0589 | 4.7534 | 25.02 | 191.8 | 0.107 |
| math/fusion_r56 | 147.84 | 1.2069 | 5.4482 | 29.65 | 193.0 | 0.107 |
| math/bias_fusion | 147.83 | 1.2069 | 5.4588 | 29.73 | 194.7 | 0.108 |
| kicad/native | 159.61 | 1.0000 | 5.9526 | 33.02 | — | — |
| kicad/training_mean | 189.62 | 1.1880 | 7.0554 | 40.37 | 599.8 (parent fit) | 0.333 (reused) |
| kicad/bias | 175.01 | 1.0965 | 6.5208 | 36.81 | 600.5 | 0.334 |
| kicad/fusion_r56 | 202.08 | 1.2661 | 7.5045 | 43.36 | 599.8 | 0.333 |
| kicad/bias_fusion | 202.15 | 1.2665 | 7.5129 | 43.42 | 601.4 | 0.334 |

The mean row reuses the fusion fit; those costs must not be counted twice. Its extraction time was not isolated from the training-stage allocation. τ includes the verifier token: 1+A/V. Acceptance%=100A/P, where A is accepted draft tokens, V verification iterations and P proposed draft tokens. Speedup is the ratio of summed native/request times, not an average of per-request multipliers.

| Domain / variant | Timed seconds | × AR (inherited timing) | Native ratio 95% interval | Capped /128 |
|---|---:|---:|---|---:|
| math/native | 155.7 | 3.924 | [1.0000, 1.0000] | 0 |
| math/training_mean | 138.0 | 4.427 | [1.1050, 1.1516] | 0 |
| math/bias | 147.0 | 4.155 | [1.0482, 1.0703] | 0 |
| math/fusion_r56 | 129.0 | 4.737 | [1.1802, 1.2361] | 0 |
| math/bias_fusion | 129.0 | 4.736 | [1.1811, 1.2351] | 0 |
| kicad/native | 4013.2 | 5.568 | [1.0000, 1.0000] | 18 |
| kicad/training_mean | 3378.0 | 6.615 | [1.1800, 1.1960] | 18 |
| kicad/bias | 3660.2 | 6.105 | [1.0911, 1.1015] | 18 |
| kicad/fusion_r56 | 3169.8 | 7.049 | [1.2548, 1.2772] | 18 |
| kicad/bias_fusion | 3168.7 | 7.052 | [1.2554, 1.2777] | 18 |

| Domain / alternative | × fusion | Paired 95% interval |
|---|---:|---|
| math/training_mean | 0.9346 | [0.9261, 0.9426] |
| math/bias | 0.8773 | [0.8612, 0.8926] |
| math/bias_fusion | 1.0000 | [0.9971, 1.0028] |
| kicad/training_mean | 0.9384 | [0.9349, 0.9419] |
| kicad/bias | 0.8660 | [0.8611, 0.8711] |
| kicad/bias_fusion | 1.0004 | [0.9996, 1.0011] |

| Domain / variant | Natural-stop prompts | × native, natural stops | Capped prompts | × native, capped |
|---|---:|---:|---:|---:|
| math/training_mean | 128 | 1.1281 | 0 | — |
| math/bias | 128 | 1.0589 | 0 | — |
| math/fusion_r56 | 128 | 1.2069 | 0 | — |
| math/bias_fusion | 128 | 1.2069 | 0 | — |
| kicad/training_mean | 110 | 1.1885 | 18 | 1.1862 |
| kicad/bias | 110 | 1.0978 | 18 | 1.0914 |
| kicad/fusion_r56 | 110 | 1.2618 | 18 | 1.2824 |
| kicad/bias_fusion | 110 | 1.2618 | 18 | 1.2848 |

Finish-reason subsets are descriptive splits of the same fixed prompts. Natural stopping is not a circuit-validity or code-correctness test.

**Finding.** The training-derived mean retains about 62% of the incremental fusion speed gain on Math and 71% on KiCad. The directly trained bias retains about 28% and 36%, respectively. Bias+fusion is indistinguishable from fusion alone in the paired timing intervals. KiCad gains persist on the 110 naturally stopped outputs; they are not confined to capped continuations.

Because the extracted mean is itself a constant vector, the weaker bias-only fit does not establish a capacity limit of constant-vector adaptation. The obtained fit, optimizer choice, generalization and CE-to-acceptance alignment can matter; this experiment does not separate those explanations.

Intervals use 10,000 paired prompt bootstrap samples, seed 20260909; they do not capture repeated-run hardware uncertainty. AR output IDs are correctness references; AR timing is inherited, not freshly measured. Full proposal counts and per-position acceptance survival are preserved in results/summary.json and acceptance_survival.csv.

**Interpretation and reproduction.** Compare retained *incremental* speed benefit as $(s_{bias}-1)/(s_{fusion}-1)$, rather than $s_{bias}/s_{fusion}$. Raw bias storage is 10,240 FP32 bytes versus 3,440,640 factor bytes, excluding serialization and shared model weights. Standalone benchmarks load exported drafts; shared-serving memory benefits must be measured separately.

setup/protocol.json, model.py, train.py and immutable setup/*.sh give the full recipe; modules/{domain}/{variant}/summary.json records training histories, optimizer settings, source hashes and allocated GPU-time. Runtime correction hooks are explicitly custom, layered over upstream vLLM; no custom token verifier is substituted. The mathematical mask, frozen gradients, training decrease, merged output and representative exact-target token checks passed before full evaluation. Machine-readable audit artifacts are in validation/. Model and dataset revisions inherit the [Math objective study](2026-09-07_dflash_lora_objective.md) and [KiCad study](2026-09-08_dflash_kicad_mapping.md). This study measures drafting efficiency, not target task accuracy.

**Measured allocation cost.** 7.6819 GPU-hours, including startup and validation. All study jobs are terminal; cross-study peak was 4 GPUs. Allocation details are in `experiments/dflash_steering_20260909/results/resources.json`. Existing feature caches remain available.
