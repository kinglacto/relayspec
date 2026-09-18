# GSM8K LoRA: feature-reconstruction mapper

A feature-MSE context mapper gives **0.9961× native-drafter speed**, with acceptance length **4.3442 versus 4.3605**. It provides no measured benefit for this target adapter. All speculative outputs match the matching AR target on 128/128 prompts,17,128 tokens each; all stop before the2,048-token cap. Equality is an inference-equivalence result, not a math-accuracy score.

## Models, data and prompts

The target is BF16 `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`) with fixed rank 32/alpha 32 attention/MLP LoRA `witcheer/qwen3-4b-gsm8k-grpo` (`f52e1ed1b3accd404d37a9621db0536dd99bdfc5`). The initial draft is `z-lab/Qwen3-4B-DFlash-b16` (`b74e3a329c4d963783143b1e970d95b002be72bd`): five blocks, width2,560. Target and drafter weights remain frozen; only the five context maps train. Original base embedding and tied vocabulary head stay frozen.

Use `openai/gsm8k`, revision `740312add88f781978c0658806c59bc2815b9866`. Python `Random(42)` selects 4,096 unique training questions and128 test questions, deduplicated by stripped-question SHA256, with no overlap. Render this user message through the base Qwen chat template with thinking disabled:

```text
Solve the math problem. Show brief reasoning, then end with '#### <answer>'.

Problem: {q}
Solution:
```

Prompt provenance is author-code revision `816390766c9251cb0e8a1699b145ec56dd83bf67`. Deployment uses original BF16 Qwen instead of the author's Unsloth4-bit derivative; generation caps and sampling are the declared experiment settings, not an author-score replication.

Generate greedy adapted-target continuations with a4,096-new-token cap; persist all token IDs. The4,096 rollouts contain 544,585 response tokens, with two cap terminations. Replay each identical prompt/response sequence through both the base and LoRA target. Capture five post-layer vectors from zero-based layers `[1,9,17,25,33]` (vLLM boundary indices2/10/18/26/34). Select one random position per four-token stratum separately in prompt and response, including partial final strata, using SHA256-derived `42:<group_id>:<segment>` seeds. Persist matched BF16 vectors, position indices, IDs and rollout hashes. The same25% positions are used for both teachers and all epochs. Human reference answers are not training labels, and generated responses are not correctness-filtered.

## Exact mapper and loss

For each layer j, map adapted-target feature $h_j$ to base-target feature $y_j$ with a bias-free square matrix $M_j$, initialized to identity. All five $M_j$ have shape2,560×2,560: **32,768,000 trainable parameters**. Let $F_0$ be the frozen2,560×12,800 fusion, and $N_0$ its frozen learned RMSNorm with epsilon1e-6. Define

$$
D(u,v)=\frac{\|u-v\|_2^2}{\|v\|_2^2+10^{-6}},\quad
\hat c=N_0(F_0[M_1h_1;\ldots;M_5h_5]),\quad
c=N_0(F_0[y_1;\ldots;y_5]).
$$

The per-position objective is

$$
\ell=\frac15\sum_{j=1}^5D(M_jh_j,y_j)+D(\hat c,c).
$$

There is **no token CE, KL or reward loss**. If example i has $n_i$ cached positions, P is the total number of positions and N=4,096, the actual batch loss is

$$
\mathcal L_B=\frac{P/N}{2048}\sum_{(i,t)\in B}\frac{\ell_{it}}{n_i}.
$$

The denominator stays2,048 for the final partial batch. This equalizes each example's total contribution rather than treating long sequences as proportionally more important. Positions are shuffled within each example with seed 42+epoch and mixed into a bounded buffer; feature-shard order is fixed.

Fused AdamW uses peak LR 1e-3, betas(0.9,0.999), epsilon1e-8, weight decay 0,5%warmup/cosine decay, gradient norm cap 1, FP32 trainable matrices and BF16 autocast. One GPU,2,048 positions/batch,116 batches/epoch, three epochs: **348 updates**. Use the final checkpoint with no dev selection. Fold each $M_j$ into its frozen fusion block, exporting a single BF16 fusion matrix with no added inference multiplication. The32.775-second fitting timer includes training, serialization and export; it excludes rollout/capture and model/optimizer setup.

## Evaluation and final results

Use vLLM0.28.0+cu129, PyTorch2.13.0+cu129, Transformers5.16.1 on L40S. Greedy temperature0, top-p1, top-k−1, seed 0, thinking disabled, output cap 2,048,15 proposals/block. FLASH_ATTN, batch invariance, synchronous scheduling, compilation mode0 and FULL_DECODE_ONLY CUDA graphs; context capacity5,120, max sequences 16, token-batch budget8,192, memory fraction 0.8, prefix cache off. The draft shares only frozen embedding/head parameters with the target.

Measure one request at a time per GPU, excluding setup, two short warmups, counter reads and cold compilation. Request time includes prefill and decode. Throughput=$N_{\mathrm{tokens}}/T$; speedups=$T_{\mathrm{reference}}/T$. Acceptance $\tau=1+A/V$, with A pooled accepted draft tokens and V verification iterations; draft-only mean=$A/V$. Terminal clipping can make tau differ from returned tokens per step. One timing observation per prompt does not quantify independent hardware-repeat variance.

| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |
|---|---|---:|---:|---:|---:|---:|---:|
| GSM8K/test128 | AR | 17,128 | 543.265 | 31.53 | — | 0.2658× | 1.0000× |
| GSM8K/test128 | Original | 17,128 | 144.389 | 118.62 | 4.3605 | 1.0000× | 3.7625× |
| GSM8K/test128 | MSE mapper | 17,128 | 144.949 | 118.17 | 4.3442 | 0.9961× | 3.7480× |

Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.

| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |
|---|---:|---:|---:|---:|---:|---|
| full | 32,768,000 | 348 | 1 | 32.775 | 0.0091 | 0.008805 → 0.003463 → 0.000735 |

The two speculative measurements use 13,227/3,936 and13,213/3,951 accepted-token/verification counts respectively. Their evaluation allocations total 445 GPU-seconds (0.1236 GPU-hours). This is separate from fitting, collection and AR-control cost.

## Reproduction and metric records

The [canonical code collection](../experiments/dflash_lora/README.md) groups this study's method sources under `src/pilot/` and the shared vLLM implementation under `src/runtime/`. Source hashes, dataset/prompt contracts and raw-measurement identities are pinned in `provenance/`; `artifacts/pilot/` links the executable backing directory and retained tensors/checkpoints.

[Complete metric CSV](../experiments/dflash_lora/results/metrics.csv) and [training CSV](../experiments/dflash_lora/results/training.csv) include all final rows, accepted/proposed token counts, verification iterations, draft-only means, acceptance rates, finish counts, fitting parameters/steps/losses, and available setup/memory measurements. The JSON also includes paired prompt intervals and available per-position counts. Shared controls are identified by identical source paths; they are not independent timing repetitions. Metrics not recorded are left unavailable.
