# NanoCoder acceptance-aware objective comparison

The target is the actual BF16 Qwen3-4B with NanoCoder active in every evaluation. This study changes the fusion-adaptation objective while retaining the completed dense experiment’s data, initialization, supervision positions and optimizer budget.

**Models, data and training.** Reuse 18,016 cached adapted-target CodeAlpaca rollouts with a 16,384-token response cap: 5,260,572 actual response tokens, rather than 18,016 full-length responses. The first response token is a clean anchor. Adjacent 15-label DFlash blocks cover the remaining 5,242,556 tokens once per epoch. All frozen target/drafter layers, embeddings, output head and RMSNorm retain their original weights. Only fusion-r56 factors are trained: 860,160 FP32 parameters, alpha/rank=1, BF16 forward computation.

For concatenated target features $h\in\mathbb R^{12800}$, the pre-normalization context is $u=(F_0+BA)h$, with $A\in\mathbb R^{56\times12800}$ and $B\in\mathbb R^{2560\times56}$.

Each fit independently starts from the original 4,096-example NanoCoder fusion checkpoint, resets AdamW, and runs 3 epochs / 6,756 updates. Global batch 8 = 2 examples/GPU × 2 GPUs × 2 accumulation steps; LR 1e-4, betas (0.9,0.999), epsilon1e-8, weight decay 0, gradient clipping 1, 5% linear warmup followed by cosine decay, seed 42, final checkpoint only. The pre-existing uniform dense fit is reused as a training reference; all four inference conditions receive fresh timing.

**Exact objectives.** Let $m_{bj}$ mark eligible response labels and $\ell_{bj}=-\log p_\theta(y_{bj}\mid h_b,\text{masked block})$, with draft positions $j=1,\ldots,15$. Each microbatch minimizes

$$L=\frac{\sum_{b,j}m_{bj}w_{bj}\ell_{bj}}{\sum_{b,j}m_{bj}w_{bj}}.$$

Uniform CE uses $w_{bj}=1$. DFlash decay uses $w_{bj}=\exp(-(j-1)/7)$. Accept-until-fail uses $w_{bj}=\operatorname{stopgrad}\left[\prod_{i<j}\mathbf1\{\arg\max p_\theta(\cdot)_i=y_{bi}\}\right]$: retain the first failure itself and mask later positions. Padding does not break the prefix.

Decay calls the pinned SpecForge implementation. AUF is our implementation of the published formula, not author-released code or a full paper replication. References: [DFlash](https://arxiv.org/html/2602.06036v1), [Spec-AUF](https://arxiv.org/html/2607.01893v1). The frozen-fusion adaptation, dense tiling and optimization recipe are declared deviations from original full-drafter training.

Memory-bounded chunks contain at most 64 blocks/example. Gradients of chunk numerators accumulate before division by the complete microbatch’s detached weight sum; normalized microbatch gradients are averaged over accumulation steps and ranks. This preserves weighting for dynamic AUF support. There are 15,727,668 eligible labels across 3 epochs; AUF activates a subset, so that count must not be described as its number of nonzero-loss labels.

**Evaluation.** Same 128 held-out prompts, 2,048 generated-token cap, thinking disabled, temperature 0 / top_p 1, top-k disabled (resolved top_k=0), 15 proposals plus verifier token, vLLM 0.28.0 on L40S with the audited batch-invariant verifier and CUDA graphs. Disjoint workers (count recorded in setup/eval_execution.json) process prompt indices; variant order rotates across workers. Speed is total output tokens divided by summed timed single-request intervals; model loading and warmup are excluded. This is a latency benchmark, not 12-client serving throughput.

| Objective | tok/s | × native | × uniform | Mean accepted length τ | Accepted/proposed | Fit seconds (2 GPUs) |
|---|---:|---:|---:|---:|---:|---:|
| native | 139.64 | 1.0000 | 0.9557 | 5.0415 | 26.94% | — |
| uniform | 146.12 | 1.0464 | 1.0000 | 5.2810 | 28.54% | 2683.4 (reused) |
| decay7 | 146.19 | 1.0469 | 1.0005 | 5.2874 | 28.58% | 2714.0 |
| auf | 149.66 | 1.0718 | 1.0242 | 5.4251 | 29.50% | 2792.1 |

τ=1+accepted draft tokens/verifier iterations, including the verifier token. Per-position survival, exact counts, cap counts, startup times and inherited AR ratios are in results/summary.json and acceptance_survival.csv. All 512 timed outputs and finish reasons match their active-target AR references. Paired 10,000-resample prompt intervals quantify prompt variability, not independent hardware-run uncertainty.

decay7 versus uniform: 1.0005×, paired 95% interval [0.9958, 1.0050].

auf versus uniform: 1.0242×, paired 95% interval [1.0156, 1.0333].

| Objective | Timed seconds | × AR (inherited timing) | Native ratio 95% interval | Capped / 128 | Fit GPU-hours |
|---|---:|---:|---|---:|---:|
| native | 202.9 | 4.483 | [1.0000, 1.0000] | 0 | — |
| uniform | 193.9 | 4.691 | [1.0345, 1.0601] | 0 | 1.491 (reused) |
| decay7 | 193.8 | 4.694 | [1.0357, 1.0594] | 0 | 1.508 |
| auf | 189.3 | 4.805 | [1.0586, 1.0868] | 0 | 1.551 |

AR timing is inherited; the matched native/uniform comparisons above use fresh measurements. Training GPU-hours count the measured fit interval on two GPUs; allocation-level costs include setup and validation separately.

**Finding.** AUF improves throughput by 2.42% over the matched uniform fit, whereas decay is indistinguishable from uniform in this trial. AUF reaches 1.0718× native and stays below the predeclared 1.10× NanoCoder mixture threshold, so no NanoCoder serving mixture is launched. Its ordinary CE becomes worse while accepted prefixes and live acceptance improve: unweighted CE alone is insufficient to rank these objectives for inference speed.

**Reproduction and scope.** setup/protocol.json pins the objective source hash and deviations; train.py, objectives.py and dense.py implement the fit. Immutable setup/*.sh recipes record the environment. Initial/final checkpoint hashes, optimizer histories and measured training GPU-hours are in modules/*/fusion_r56/summary.json. Raw AR-exact outputs and fixed-prefix CE/first-failure probes are preserved. Data/model revisions and prompt construction inherit the completed [dense study](2026-09-09_dflash_nanocoder_dense.md). Validation includes manual full-vocabulary CE, edge-case support, full/chunk gradient agreement and distributed training checks; machine-readable audits live in validation/. No code-execution quality or target capability gain is inferred from acceptance.

**Fixed-prefix diagnosis.** Same 128 saved prefixes, up to 8 fixed anchors each. CE below is ordinary unweighted CE for comparability, regardless of training objective. These prefix lengths exclude the verifier token and are not live τ.

| Fit | CE | Top1 % | Fixed-prefix draft length | Extended / shortened vs uniform |
|---|---:|---:|---:|---|
| native | 2.2607 | 50.39 | 4.7256 | — |
| uniform | 1.8514 | 55.75 | 5.5020 | — |
| decay7 | 1.8555 | 55.50 | 5.4893 | 34 / 50 |
| auf | 2.1542 | 56.16 | 5.7578 | 130 / 81 |

Full first-failure transitions, position-wise survival and correction spectra are retained in analysis_*.json and paired_uniform.json.

**Measured allocation cost.** 3.6681 GPU-hours, including startup and validation. All study jobs are terminal; cross-study peak was 4 GPUs. Allocation details are in `experiments/dflash_nanocoder_objectives_20260909/results/resources.json`. Existing feature caches remain available.
