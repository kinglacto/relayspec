# Rust coding-LoRA: adaptation location and capacity

Follow-up to the [coding-LoRA study](2026-09-09_dflash_coding_lora.md). All target calls use the same frozen Qwen3-4B + RustMentor LoRA. Reuse its pinned model/data revisions, exact4096 cached training examples, dense five-layer BF16 features,128 evaluation messages, nonthinking greedy decoding and2048 evaluation cap. No new generation or target fitting. Same vLLM/L40S runtime; original-drafter/AR/fusion-r56/compressed-r2 rows are shared completed references, not new measurements.

## Architecture and training

Compare previously used adaptations, all initialized to the original drafter:

- **Drafter-wide LoRA r3/r12:** for q/k/v/o/gate/up/down projections in every draft block, $W^{\prime}=W_0+(\alpha/r)BA$, $\alpha=r$, random A/zero B. Fusion, embeddings/head and remaining parameters stay frozen. Trainable counts860,160 and3,440,640.
- **Fusion LoRA r224:** $F^{\prime}=F_0+BA$, $B\in\mathbb R^{2560\times224}$, $A\in\mathbb R^{224\times12800}$, $\alpha/r=1$. Train3,440,640 parameters; body frozen. This matches the body-r12 parameter budget; prior fusion-r56 matches body-r3.
- **Five full maps:** learn five identity-initialized $W_i\in\mathbb R^{2560\times2560}$, holding the original fusion blocks $F_{0i}$ frozen; context is $N(\sum_i F_{0i}W_i h_i)$. Train32,768,000 parameters using the previously tested MapProjection implementation. Fold $[F_{01}W_1,\ldots,F_{05}W_5]$ into one native fusion projection for inference. If each frozen fusion block is full rank, this can represent the same effective linear fusion matrices as full fusion; its optimization parameterization still differs.
- **Full fusion:** directly optimize all32,768,000 entries of F, initialized at $F_0$. Body and normalization frozen; no added inference layer.

Use unchanged SpecForge OnlineDFlashModel revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef and the parent report's hard-token CE:

$$
L_{micro}=-\frac{\sum_{i,a,k}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\qquad L_{step}=\tfrac14\sum_{g=1}^2\sum_{b=1}^2L_{micro,g,b}.
$$

Eight sampled response anchors/example/forward; block16, clean anchor plus15 mask tokens151669; future context excluded and blocks isolated. No MSE/KL/position decay. Same three epochs/1536updates, seed42, final checkpoint, no dev selection. Two GPUs per fit, microbatch2/GPU, accumulation2/effectivebatch8. FP32 trainables, BF16 autocast; fused AdamW LR1e-4, betas(.9,.999), eps1e-8, wd0, clip1,5%warmup/cosine. Fixed shard/length ordering and deterministic anchor seeds match the parent implementation. Export merges LoRA weights into the native draft layout; no additional runtime adapter kernels.

## Evaluation contract

Same128 prompts and same target LoRA as controls; fresh trained-model runs on node06 L40S, at most4 assistant GPUs. Greedy temperature0/top-p1/top-k−1, seed0, thinking disabled,15 proposals,8192 context,2048 response cap, FLASH_ATTN, batch-invariant synchronous vLLM, compilation0/FULL_DECODE_ONLY graphs, prefix cache off. Four one-request-at-a-time shards/configuration. Exact AR token IDs and finish reasons are required on every prompt. Latency includes prefill+generation; setup/warmup/cold-JIT repeats are separate.

Speed=$T_{reference}/T_{variant}$; tokens/s=n/T. Tau=1+$A/V$ includes verifier bonus, draft-only acceptance length=$A/V$, acceptance rate=$A/P$, position survival=$C_k/V$. Confidence intervals are10000 paired prompt bootstraps, seed20260908, not hardware-trial intervals. Reusing this set for architecture exploration makes the best row exploratory, not an independent confirmation. The desired10% gain is not a reporting filter; all completed variants appear below. No code-accuracy or target-capability gain is established.

## Results

| Configuration | Parameters trained | Tok/s | vs original |95% CI| vs AR | Tau | Accepted/proposed | Fit seconds | Exact/128 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| native (shared) | 0 | 71.17 | 1.0000× | [1.0000,1.0000] | 2.2161× | 2.5150 | 0.1010 | — | 128 |
| fusion_r56 (shared) | 860,160 | 72.70 | 1.0214× | [1.0165,1.0262] | 2.2636× | 2.5669 | 0.1045 | 229.5 | 128 |
| fusion_svd2 (shared) | 860,160 | 72.77 | 1.0225× | [1.0176,1.0273] | 2.2661× | 2.5682 | 0.1045 | 229.5 | 128 |
| draft_r3 | 860,160 | 73.68 | 1.0353× | [1.0303,1.0403] | 2.2943× | 2.6091 | 0.1073 | 274.4 | 128 |
| draft_r12 | 3,440,640 | 74.98 | 1.0536× | [1.0483,1.0588] | 2.3348× | 2.6488 | 0.1099 | 278.3 | 128 |
| fusion_r224 | 3,440,640 | 73.18 | 1.0283× | [1.0233,1.0331] | 2.2788× | 2.5817 | 0.1054 | 231.0 | 128 |
| fusion_full | 32,768,000 | 75.02 | 1.0541× | [1.0485,1.0597] | 2.3361× | 2.6500 | 0.1100 | 256.6 | 128 |
| maps_full | 32,768,000 | 75.88 | 1.0662× | [1.0573,1.0748] | 2.3628× | 2.6782 | 0.1119 | 248.4 | 128 |

The strongest tested variant is five full maps: 1.0662× original speed (95% paired prompt interval1.0573–1.0748), below the desired1.10×. At matched parameter budgets, body adaptation exceeds fusion LoRA: r3 versus fusion-r56 gives1.0353× versus1.0214×; r12 versus fusion-r224 gives1.0536× versus1.0283×. The five full maps are only about1.20% faster than body-r12 while training9.52× as many parameters. This is a modest improvement, not a strong coding-domain gain or an upper bound on what other objectives/data could achieve. These small between-variant timing gaps need independent trials before being treated as robust deployment advantages.

Compressed-r2 inherits the fusion-r56 fit; its stored factor count is30,720, not the training parameter count.

| Fit | Epoch mean CE | Training GPU-hours |
|---|---|---:|
| draft_r3 | 4.510155 → 4.338400 → 4.313333 | 0.1525 |
| draft_r12 | 4.441617 → 4.272203 → 4.243627 | 0.1546 |
| fusion_r224 | 4.462951 → 4.391314 → 4.377760 | 0.1283 |
| fusion_full | 4.400820 → 4.277143 → 4.251103 | 0.1425 |
| maps_full | 4.450413 → 4.267753 → 4.138803 | 0.1380 |

Incremental allocation: 2.7878 actual GPU-hours (3.0667 conservative charge), including checks and new training/evaluation. Parent collection/cache/control costs are reported separately.

Independent Slurm audit: all35 jobs completed, observed peak3 concurrent GPUs under the four-GPU limit; GPU-job span81.28 minutes including checks, scheduling and orchestration gaps. All learned artifacts were backed up and hash-verified.

Full counts, request seconds, acceptance without bonus, all15 survival positions, cap counts, memory observations and confidence intervals: `experiments/dflash_coding_lora_20260908/results/architectures.json`. Raw outputs: `measurements/architecture_full_*`; recipes and source hashes: `setup/`, `modules/full/*/summary.json`; entry points `model.py`, `train.py`, `maps_model.py`, `train_maps.py`, `evaluate_variants.py`, `architecture_pipeline.py`, `maps_pipeline.py`, `report_architectures.py`. MoE remains held.
