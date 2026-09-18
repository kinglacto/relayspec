# GSM8K LoRA: token-trained interface versus drafter LoRA

The token-trained mapper improves mean acceptance length from **4.3605 to 5.6448** and gives **1.2733× speedup over the unchanged drafter**. Direct drafter LoRA reaches 5.6808 and 1.2847×. All four speculative pipelines match the saved adapted-target autoregressive token IDs and finish reasons on **128/128 prompts**, with **17,128 tokens each**.

Acceptance is the pooled vLLM convention, **1 + accepted draft tokens / verification steps**, including the bonus token. Original/MSE/CE-mapper/draft-LoRA counters are respectively 13,227/3,936; 13,213/3,951; 14,097/3,035; and 14,108/3,014. Terminal clipping means these counters need not sum to the retained output count. CE mapper acceptance is 29.45% higher than the original control; request latency is 21.46% lower. Its measured throughput is 99.11% of direct drafter LoRA's throughput.

The mapper can improve acceptance while the drafter backbone stays frozen. This supports token-level adaptation as a viable diagnostic direction. It does **not** yet isolate a LoRA-specific advantage: GSM8K domain adaptation may also help a drafter serving the unadapted target. The MSE fit uses different sampling and optimizer settings, so this is not a controlled loss-only ablation. The approximately 0.9% difference between the two new methods is not a repeated-run significance result. Matched base-target controls are reported separately in the training-target study; this comparison alone does not isolate target-specific adaptation.

## Parameterization

For five adapted-target features $h_j$, identity-initialized $M_j$ map2,560→2,560 and only these matrices train. With frozen fusion blocks $F_{0,j}$ and frozen RMSNorm $N_0$,

$$
c=N_0\left(\sum_{j=1}^5F_{0,j}M_jh_j\right),\qquad
F_{export}=[F_{0,1}M_1,\ldots,F_{0,5}M_5].
$$

The mapper has32,768,000 parameters. The comparator instead trains rank 112/alpha 112 updates $W=W_0+BA$ in q/k/v/o/gate/up/down of all five draft blocks,32,112,640 parameters, random A/zero B initialization, no LoRA dropout or bias. Both retain frozen original embedding, head and normalization. Matrices are merged into BF16 exports for inference.

## Data and training

Reused the existing 4,096 unique GSM8K training rollouts and 128 disjoint test prompts from the [LoRA pilot](2026-09-07_dflash_lora_pilot.md). Target: `Qwen/Qwen3-4B` plus `witcheer/qwen3-4b-gsm8k-grpo`, adapter revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`. Dataset `openai/gsm8k` revision `740312add88f781978c0658806c59bc2815b9866`; author prompt source revision `816390766c9251cb0e8a1699b145ec56dd83bf67`. Exact selected messages and IDs remain in the parent family's `setup/math_{train,eval}.json` and `setup/math_contract.json`.

Training/test selection uses Python Random(42), unique stripped-question SHA256 IDs and disjoint train/test splits. The user message is `Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\nProblem: {q}\nSolution:`, rendered with the base Qwen chat template and thinking disabled.

The cached target revision is `1cfa9a7208912126459214e8b04321603b3df60c`; original `z-lab/Qwen3-4B-DFlash-b16` drafter revision is `b74e3a329c4d963783143b1e970d95b002be72bd`. Download metadata and reused runtime-source hashes are recorded in `results/model_provenance.json`.

The 4,096-token training response cap is unchanged. Saved responses total 544,585 tokens; 4,094 stop naturally and two hit the cap. New native-vLLM capture persists all five adapted-target context vectors at every token on these saved sequences: 930,941 prompt-plus-response positions, 128 shards, **23,840,147,904 bytes (23.84 GB)**. Original paired 25% feature caches remain intact. Dense context supports the block attention objective; supervision still samples eight response anchors per example rather than training on every output position.

Training uses unchanged concrete DFlash model, mask, block construction and hard-token CE from [SpecForge revision 953d43a](https://github.com/sgl-project/SpecForge/tree/953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef), with PyTorch SDPA. For a microbatch, eight valid anchors per example are sampled uniformly without replacement. Each block has one clean anchor token and 15 mask tokens. Context attention admits only target hidden states strictly before the anchor; attention inside a draft block is bidirectional and blocks cannot attend to each other. For anchor `a`, position `j` predicts saved target token `x[a+j]`, not a shifted label. The clean anchor, padding and nonsupervised positions receive no loss.

$$
\mathcal L_{\mathcal B}
=-\frac{\sum_{i,a}\sum_{j=1}^{15}m_{iaj}\log q_\theta(x_{i,a+j}\mid H^{\mathrm{adapted}}_{i,<a},x_{i,a},\mathrm{MASK}^{15})_j}
{\sum_{i,a}\sum_{j=1}^{15}m_{iaj}}.
$$

The vocabulary head is frozen. Full-vocabulary CE is reduced in two-block chunks to bound memory; no position loss decay, soft-logit KL or acceptance-specific auxiliary term is used. Each optimizer step averages four locally token-normalized losses: $L_{\mathrm{step}}=(1/4)\sum_{g=1..2,\ b=1..2}L_{g,b}$. This differs from one global token normalization when valid-token counts vary. Eligible anchors have both $x[a]$ and $x[a+1]$ inside the response; mask token ID151669. The five selected layers are zero-based[1,9,17,25,33], each width2,560. RMSNorm retains its frozen gain and epsilon1e-6.

| Variant | Trainable parameters | Initialization | Export |
|---|---:|---|---|
| Five context maps, each 2,560 → 2,560 | 32,768,000 | Identity; original fusion and backbone frozen | Fold each map into its original fusion weight block |
| Drafter LoRA on q/k/v/o/gate/up/down in all five layers | 32,112,640 | Rank 112, alpha 112, zero initial update | Merge into the original BF16 draft checkpoint schema |

Both use fused AdamW with betas(0.9,0.999), epsilon1e-8, learning rate1e-4, weight decay 0, gradient clipping1,5%warmup/cosine, seed 42, FP32 trainables and BF16 forward autocast. Two examples per GPU, two GPUs per variant, two gradient-accumulation steps: effective batch eight. Same example ordering and anchor seeds; **three epochs, 1,536 optimizer updates, final checkpoint, no dev selection**. Original embedding/head weights are frozen and tied; the target LoRA does not modify them. Both exports use the existing native DFlash serving architecture without additional mapper or draft-LoRA kernels.

Mapper epoch mean microbatch CE: 1.8940 → 1.6415 → 1.4558. Drafter LoRA: 1.8573 → 1.6174 → 1.5541. These are training losses, not held-out loss estimates.

Declared upstream deviations: eight anchors rather than the default 512; custom trainable-parameter selection and export; this existing GSM8K data and prompt; dense vLLM pooling for context capture; concrete-module imports bypass unrelated strategy registration. This is not an official DFlash paper reproduction. The adapter is deployed on BF16 Qwen rather than its author's Unsloth 4-bit setup, as already recorded in the parent pilot.

## Evaluation and execution cost

Native **vLLM 0.28.0+cu129**, PyTorch 2.13.0+cu129, Transformers 5.16.1, PEFT 0.20.0; node12 L40S GPUs. Greedy, thinking disabled, 2,048-token evaluation cap, block size 16 / 15 speculative tokens. Batch invariance, synchronous scheduling, no torch.compile, FULL_DECODE_ONLY CUDA graphs, FlashAttention. One request at a time per worker. Two disjoint 64-prompt workers per new variant use four GPUs total.

Timings sum measured request wall time, excluding setup, warmup and separately retained first-use compilation retries. Acceptance counters are read outside the timer. The draft uses frozen embedding/head parameters; target LoRA wrapper state is isolated. The shared AR reference takes 543.265 seconds; native/MSE controls use the same fixed prompt contract. All sequences finish before the cap. There is one measured generation per prompt and no claim about saturated server throughput or repeated-run variance.

Manual review includes test indices 0, 7 and 47 (the longest response). All new outputs match the same reference token arrays. Index 7 retains the target's incorrect answer of 8 instead of 16; equality is an inference-equivalence result, not a task-accuracy score. Mask, gradient, export, boundary-case and small-runtime checks are retained as JSON within the run family.

The study consumes0.6797 GPU-hours including validation; the collection/training/evaluation stages consume0.5458 GPU-hours. Fitting loops use 0.1113 and0.1249 GPU-hours. These costs exclude shared training rollout generation, MSE fitting and reference measurements. Four-GPU aggregate limit; per-prompt summed time is not multiworker elapsed time.

Charging448 GPU-seconds of shared dense capture and468 GPU-seconds of mapper fitting allocation gives 916 GPU-seconds. At0.2421 seconds saved per comparable request, capture-plus-fit amortizes after approximately 3,784 requests; this excludes generation and deployment costs.

## Complete results and fitting records

| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |
|---|---|---:|---:|---:|---:|---:|---:|
| GSM8K/test128 | AR | 17,128 | 543.265 | 31.53 | — | 0.2658× | 1.0000× |
| GSM8K/test128 | Original | 17,128 | 144.389 | 118.62 | 4.3605 | 1.0000× | 3.7625× |
| GSM8K/test128 | MSE mapper | 17,128 | 144.949 | 118.17 | 4.3442 | 0.9961× | 3.7480× |
| GSM8K/test128 | CE mapper | 17,128 | 113.401 | 151.04 | 5.6448 | 1.2733× | 4.7907× |
| GSM8K/test128 | Body LoRA r112 | 17,128 | 112.395 | 152.39 | 5.6808 | 1.2847× | 4.8335× |

Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.

| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |
|---|---:|---:|---:|---:|---:|---|
| full/lora | 32,112,640 | 1536 | 2 | 224.801 | 0.1249 | 1.857326 → 1.617403 → 1.554068 |
| full/mapper | 32,768,000 | 1536 | 2 | 200.402 | 0.1113 | 1.894004 → 1.641520 → 1.455785 |

## Reproduction and metric records

The [canonical code collection](../experiments/dflash_lora/README.md) groups this study's method sources under `src/objective/` and the shared vLLM implementation under `src/runtime/`. Source hashes, dataset/prompt contracts and raw-measurement identities are pinned in `provenance/`; `artifacts/objective/` links the executable backing directory and retained tensors/checkpoints.

[Complete metric CSV](../experiments/dflash_lora/results/metrics.csv) and [training CSV](../experiments/dflash_lora/results/training.csv) include all final rows, accepted/proposed token counts, verification iterations, draft-only means, acceptance rates, finish counts, fitting parameters/steps/losses, and available setup/memory measurements. The JSON also includes paired prompt intervals and available per-position counts. Shared controls are identified by identical source paths; they are not independent timing repetitions. Metrics not recorded are left unavailable.
