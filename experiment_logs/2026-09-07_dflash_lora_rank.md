# LoRA drafter rank and compression study — 2026-09-07

A two-direction fusion update preserves essentially all of the trained rank 56 fusion update’s latency reduction on a fresh 128-prompt GSM8K set. Removing those directions removes the measured gain. The same trained fusion also improves the base target without LoRA, so these results support workload adaptation and do not isolate a LoRA-specific repair mechanism.

## Method overview

The experiment asks whether adapting only the target-feature fusion can match adaptation throughout a frozen pretrained drafter, and how much of the learned update is needed at inference.

1. Generate greedy continuations for 4,096 training questions using Qwen3-4B plus the fixed math LoRA. Save token IDs.
2. Replay those sequences through the same target and cache five layers of hidden features at every position. These stages use the shared cached training set.
3. Train fusion-only adapters, parameter-matched drafter-wide adapters, and a full-fusion control with the same sampled-block token CE recipe. Use each final checkpoint.
4. Merge updates into the original draft and benchmark against the unchanged draft and matching autoregressive target. Compress selected learned updates and evaluate them without retraining.
5. Confirm the smallest matched pair on 128 fresh questions, repeat with three training seeds, and test the same adapters against the target without its LoRA.

## Methods

### Models and data provenance

| Component | Repository | Pinned revision |
|---|---|---|
| Base target | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Target LoRA | `witcheer/qwen3-4b-gsm8k-grpo` | `f52e1ed1b3accd404d37a9621db0536dd99bdfc5` |
| Initial draft | `z-lab/Qwen3-4B-DFlash-b16` | `b74e3a329c4d963783143b1e970d95b002be72bd` |
| Training implementation | SpecForge | `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef` |
| Dataset | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` |

The target LoRA has rank 32 and alpha 32 and modifies attention/MLP projections, not embedding/head. It was published for an Unsloth four-bit derivative; applying it to the original BF16 target is an explicit deployment deviation from the author's setup.

The target and its LoRA remain frozen. The draft has five blocks, width 2,560, intermediate size 9,728, 32 attention heads, eight KV heads and head dimension 128. Its original Qwen embedding and tied output head are external shared frozen weights. “Training LoRA” below refers to a drafter adapter, not retraining the target adapter.

### Saved training sequences and feature capture

We reused 4,096 GSM8K training questions and their **adapted-target-generated continuations**, not the human reference solutions as CE labels. The generated-response cap was 4,096, not a fixed sequence length: the responses contain 544,585 tokens, 4,094 stopped naturally and two reached the cap. Generation was greedy with thinking disabled. There is no correctness filtering or reward optimization.

The exact user-message text, rendered through the target chat template, is:

```text
Solve the math problem. Show brief reasoning, then end with '#### <answer>'.

Problem: {q}
Solution:
```

In the parent token-objective study, saved prompt-plus-response token IDs were replayed through the adapted target using vLLM pooling capture. This computes hidden states without decoding another response. It persisted BF16 features at all 930,941 prompt-plus-response positions (23.84 GB), along with token IDs and provenance. Each position has five concatenated vectors of total width 12,800.

The draft config selects zero-based target layer IDs `[1,9,17,25,33]`; vLLM capture uses boundary indices `(2,10,18,26,34)` for their post-layer states. These are different indexing conventions for the same five representations.

**Fitting uses cached adapted-target features; no target forward pass or second teacher is needed during optimization.**

The original 128 evaluation questions and fresh 128 confirmation questions come from GSM8K test. The fresh subset was reserved before the rank results using Python `Random(20260907)`, excluding all original train/eval stripped-question SHA256 IDs. It is saved in `setup/confirmation_eval.json`. There is no dev set or best-checkpoint selection.

### Exact parameterizations

Use column vectors. Concatenate the five target features at position t:

$$
h_t=[h_t^{(1)};\ldots;h_t^{(5)}]\in\mathbb R^{12800},\qquad F_0\in\mathbb R^{2560\times12800}.
$$

The original conditioning vector is

$$
c_t=\operatorname{RMSNorm}_\gamma(F_0h_t),\qquad
\operatorname{RMSNorm}_\gamma(u)=\gamma\odot\frac{u}{\sqrt{\frac1{2560}\sum_j u_j^2+10^{-6}}}.
$$

**Fusion LoRA:** replace only the projection by

$$
F_\phi=F_0+\frac\alpha r BA=F_0+BA,
\quad B\in\mathbb R^{2560\times r},\quad A\in\mathbb R^{r\times12800}.
$$

Alpha equals rank, dropout is zero and there is no trainable bias. PEFT's default initialization uses random A and zero B, starting with the original effective projection. All transformer blocks, norms, embedding and head stay frozen. The trainable count is

$$
P_{\rm fusion}(r)=r(2560+12800)=15360r.
$$

**Drafter-wide LoRA:** freeze fusion and add independent $B_\ell A_\ell$ updates to q/k/v/o/gate/up/down projections in each of five draft blocks. Norms, embedding and head stay frozen. Its count is

$$
P_{\rm body}(r)=5r[2(4096+2560)+2(1024+2560)+3(9728+2560)]=286720r.
$$

Consequently fusion ranks 56/112/224 exactly match body ranks 3/6/12 in trainable parameters. Numerical ranks are not equal, because the update locations and matrix dimensions differ.

**Direct full fusion:** train all 32,768,000 entries of F, initialized at $F_0$. Everything else is frozen. This is not full-drafter training.

**Full mapper reference:** reuse the parent CE fit with five identity-initialized square matrices $M_i\in\mathbb R^{2560\times2560}$. Partition $F_0=[F_{0,1},\ldots,F_{0,5}]$. Then

$$
c_t=\operatorname{RMSNorm}_\gamma\left(\sum_{i=1}^{5}F_{0,i}M_i h_t^{(i)}\right),
\quad F_{\rm folded}=[F_{0,1}M_1,\ldots,F_{0,5}M_5].
$$

Only the five maps train, totaling 32,768,000 parameters; $F_0$ stays frozen. This differs from optimizing F directly, despite exporting one fusion matrix. The parent fit took 200.402 seconds on two GPUs with the same CE/anchor recipe. No embedding/head map is trained here.

### Anchor sampling, inputs and causal visibility

Let example i have full tokens $x_{i,0},\ldots,x_{i,n_i-1}$, and response mask $m_{i,t}$, equal to one on saved response tokens and zero on prompt/padding. Eligible anchors are

$$
\mathcal C_i=\{a:0\le a<n_i-1,\ m_{i,a}=m_{i,a+1}=1\}.
$$

Sample up to eight eligible anchors uniformly without replacement per example, resampling each forward pass. Sort selected positions for block construction.

For anchor a, the draft receives one block

$$
[x_{i,a},\mathrm{MASK},\ldots,\mathrm{MASK}]
$$

of length 16, with mask ID 151669 and absolute positions a through a+15. The first token is clean; the next 15 are predicted simultaneously. The draft does not receive the intervening ground-truth continuation tokens inside this block.

The SDPA attention mask allows a block to see target context positions **t < a**, and the anchor/noise positions within its own block. It forbids target features at a or later and forbids other sampled blocks. Thus future features can exist in the file without being visible to that block. Prompt features provide context, but prompt tokens do not supply loss labels. Labels past the response end are excluded.

**Dense storage is not dense supervision.** Eight anchors provide at most 120 supervised slots per example per epoch. Blocks may overlap, so tokens may be supervised repeatedly; terminal blocks can supply fewer slots. We did not train loss at every response position.

### Exact loss and distributed reduction

Let $z_{i,a,k,v}$ be the draft logit for vocabulary token v at offset k, and

$$
q_\phi(v\mid i,a,k)=\frac{\exp z_{i,a,k,v}}{\sum_{u=1}^{151936}\exp z_{i,a,k,u}}.
$$

For retained anchors define

$$
w_{i,a,k}=\mathbf1[1\le k\le15]\mathbf1[a+k<n_i]m_{i,a+k}.
$$

Padded/invalid anchors receive weight zero. The exact loss for one local two-example microbatch is

$$
\boxed{\mathcal L_{\mathcal B}(\phi)=
\frac{\sum_{i\in\mathcal B}\sum_{a\in\mathcal A_i}\sum_{k=0}^{15}
w_{i,a,k}[-\log q_\phi(x_{i,a+k}\mid i,a,k)]}
{\sum_{i\in\mathcal B}\sum_{a\in\mathcal A_i}\sum_{k=0}^{15}w_{i,a,k}}.}
$$

Normalize CE by the number of valid supervised slots in each microbatch. Compute the vocabulary head/loss in chunks of two blocks to limit memory, summing numerators and denominators before dividing.

**Actual settings: `loss_type='dflash'`, `loss_decay_gamma=None`.** Eligible block offsets receive uniform weight. Optional upstream exponential position decay was disabled. “Unchanged upstream CE” refers to the canonical implementation with these explicit settings, not an exact match to every DFlash paper hyperparameter. There is no hidden-state MSE, soft-target KL, label smoothing, reward term, direct acceptance objective or additional regularizer in these fits.

Each GPU accumulates two microbatches with `loss/2`; DDP averages across two ranks. Hence the update gradient corresponds to

$$
\mathcal L_{\rm step}=\frac14\sum_{g=1}^{2}\sum_{b=1}^{2}\mathcal L_{g,b}.
$$

This averages four separately normalized microbatch losses. When valid-token counts differ, it is not identical to normalizing all eight examples by a single global token count. Every compared fit uses the same reduction.

All newly trained variants and the parent full mapper use this hard-token CE. Compression has no training loss. The feature-reconstruction pilot uses MSE; it is not CE-trained.

### Optimization, precision and checkpoint selection

| Setting | Actual value |
|---|---|
| Examples / epochs | 4,096 / 3 |
| GPUs per fit | 2, DDP; at most 4 assistant GPUs in concurrent jobs |
| Per-GPU microbatch / accumulation | 2 examples / 2 microbatches |
| Effective batch | 8 examples |
| Updates per epoch / total | 512 / 1,536 |
| Optimizer | Fused AdamW; betas (0.9,0.999), epsilon 1e-8 |
| Weight decay / gradient norm cap | 0 / 1 |
| Peak learning rate | 1e-4 |
| Frozen / trainable parameters | BF16 / FP32 |
| Forward | BF16 CUDA autocast, upstream PyTorch SDPA |
| Checkpoint | Final after three epochs, no dev selection |

Use 5% linear warmup followed by cosine decay to zero across 1,536 updates. Shuffle feature shards and rows each epoch, bucket nearby sequence lengths to reduce padding, and partition batches across the two GPUs. Seeds 42/43/44 vary adapter initialization and anchor draws while keeping data order fixed. Check gradients for finiteness and clip before each optimizer step.

Reported fit seconds start after model/DDP/optimizer setup and include data loading, training and final synchronization. They stop before serialization/export. Slurm accounting includes setup/export separately. The seven initial fit loops total 0.766 GPU-hours; the whole study additionally includes checks, repeated fits, evaluations and compression.

### Merging and post-training compression

Every measured model is a full statically merged BF16 checkpoint. Fusion export is

$$
F_{\rm export}=\operatorname{BF16}(\operatorname{FP32}(F_0)+BA).
$$

There is no extra unfused LoRA branch in this measured inference path. Compact factors establish storage potential, not measured dynamic adapter switching or shared GPU-resident memory savings.

For the saved raw FP32 fusion factors, form $\Delta F=BA$, with

$$
\Delta F=U\Sigma V^\top,\quad
\Delta F_k=U_k\Sigma_kV_k^\top,\quad
E_k=\frac{\sum_{j\le k}\sigma_j^2}{\sum_j\sigma_j^2}.
$$

We compute this truncated SVD through the FP32 Gram eigendecomposition with TF32 disabled, storing $B_k=U_k$ and $A_k=U_k^\top\Delta F$. Check source-weight reconstruction before compression and verify the truncation against a small SVD reference.

Retaining k directions exports $\operatorname{BF16}(F_0+\Delta F_k)$. Removing the leading k exports

$$
F_{{\rm tail},k}=\operatorname{BF16}(F_0+\Delta F-\Delta F_k).
$$

We retained ranks 1/2/4 of fusion-r56 and removed its leading two directions. These interventions have **no retraining**. Rank 2 stores 30,720 FP32 parameters (122,880 payload bytes; 123,024 bytes including safetensors metadata), but inherits the rank-56 source's 860,160-parameter training cost.

The direct-full and full-mapper rank-56 compression controls instead subtract original BF16 weights from trained BF16 exports, then cast to FP32. Their spectra include export rounding. This differs from raw-factor intrinsic update spectra.

The body control compresses each of 35 rank-3 updates independently to rank 1 using QR and an SVD of the 3-by-3 core. It stores 286,720 factor parameters, 9.33 times the fusion-r2 count, and inherits rank-3 source training cost. This is an exploratory one-seed control.

For seed comparisons, QR gives orthonormal row/column-space bases Q. Singular values of $Q_s^\top Q_t$ are principal-angle cosines. Update similarity is

$$
\frac{\langle\Delta F_s,\Delta F_t\rangle_F}{\|\Delta F_s\|_F\|\Delta F_t\|_F}.
$$

These are stability diagnostics for this workload, not a theorem of universal rank-two adaptation or a unique optimum.

### Evaluation and exact metric definitions

Evaluation uses vLLM 0.28.0+cu129 on L40S, BF16, greedy temperature 0, seed 0, 2,048 output-token cap, thinking disabled. SamplingParams leaves top-p/top-k at defaults (1/-1); greedy decoding does not draw samples. Runtime settings: FLASH_ATTN, synchronous scheduling, batch-invariant execution, compilation mode 0, resolved FULL_DECODE_ONLY CUDA graphs, model capacity 5,120, max sequences 16, batched-token capacity 8,192, memory utilization 0.8, prefix caching off. Each speculative block proposes 15 tokens.

The timer submits **one prompt at a time per engine/GPU**. Workers can handle disjoint prompt shards concurrently. “Request seconds” sums individual call durations, not multiworker job wall time, and is not saturated throughput. It includes prompt processing and generation. Setup, two short training-prompt warmups, counter reads and monitoring RPCs are excluded. A detected first-use JIT call is retained as cold timing and repeated for the warm measurement.

For $T_v=\sum_i t_{v,i}$ and identical output count $N=\sum_i n_i$,

$$
\mathrm{TPS}_v=N/T_v,\qquad
S_{v,\rm AR}=T_{\rm AR}/T_v,\qquad
S_{v,0}=T_0/T_v.
$$

Here 0 denotes the original draft. Speedups are ratios of total times, not means of per-prompt speed ratios. Acceptance is

$$
\tau_v=1+\frac{\sum_i A_{v,i}}{\sum_i V_{v,i}},
$$

where A counts accepted proposed draft tokens and V counts verification iterations. One is added for the bonus-token convention. EOS/terminal clipping means this need not exactly equal retained tokens per verification iteration.

Paired bootstrap uses 10,000 shared resamples of the 128 question indices (NumPy seed 20260907), recomputes the total-time ratio, and reports percentiles 2.5/97.5. It measures prompt variation, not independent hardware-repeat uncertainty. Three-seed summaries use sample SD, with reused control timings.

Each speculative token list and finish reason is compared by question ID with the corresponding target's AR output. Base and adapted targets have separate references. Across all 28 full speculative comparisons, 3,584 prompt comparisons and 515,142 output tokens agree exactly. This is evidence on tested inputs, not proof for all inputs or a measure of math accuracy.

For correctness, share frozen embedding/head **parameters**, not target LoRA wrapper objects, with the draft. Verify causal visibility, frozen weights and merged-weight reconstruction before running the full benchmark; detailed checks are retained in machine-readable audits.

### Why a frozen backbone can improve

The effective draft distribution is $q_\phi=D_{\theta_0}(c_\phi(h),\text{anchor/masks})$. Training the interface changes the frozen backbone's activations and predictions. Target-generated token labels supply behavioral supervision even though transformer weights remain fixed.

Better use of target features, workload-specific continuation preferences and fewer local draft errors are plausible mechanisms; this does not establish new mathematical reasoning capability. For greedy verification, if L is accepted draft-prefix length and K=15,

$$
\mathbb E[L]=\sum_{k=1}^{K}\Pr(L\ge k)
=\sum_{k=1}^{K}\Pr(\text{first k proposed tokens all match}).
$$

Correcting an early mismatch can preserve later proposals. This identity makes no independence assumption, and CE remains a surrogate for the prefix statistic. The base-target improvement reported below prevents attributing all gains to target-LoRA repair.

## Complete rank, compression and seed results

The screening cohort is the original128 test prompts; heldout/base and heldout/adapted use a separate128-question subset fixed before examining the rank results. Rows with seed 43/44 share those held-out prompts and control measurements. There are28 scientific speculative pipelines,3,584 exact prompt comparisons and515,142 output tokens, plus the reference rows below. The table contains every evaluated rank, compressed/deleted update, seed and target condition.

| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |
|---|---|---:|---:|---:|---:|---:|---:|
| screening/adapted | fusion_full | 17,128 | 114.254 | 149.91 | 5.6094 | 1.2638× | 4.7549× |
| screening/adapted | draft_r12 | 17,128 | 114.539 | 149.54 | 5.5788 | 1.2606× | 4.7430× |
| heldout/adapted | full_mapper | 19,070 | 123.430 | 154.50 | 5.7172 | 1.2599× | 4.9045× |
| screening/adapted | draft_r6 | 17,128 | 114.919 | 149.04 | 5.5421 | 1.2564× | 4.7274× |
| screening/adapted | fusion_svd56 | 17,128 | 115.198 | 148.68 | 5.5653 | 1.2534× | 4.7159× |
| screening/adapted | fusion_r224 | 17,128 | 116.965 | 146.44 | 5.4553 | 1.2345× | 4.6447× |
| screening/adapted | draft_r3 | 17,128 | 117.230 | 146.11 | 5.4622 | 1.2317× | 4.6342× |
| screening/adapted | fusion_r112 | 17,128 | 118.052 | 145.09 | 5.4143 | 1.2231× | 4.6019× |
| screening/adapted | fusion_r56 | 17,128 | 118.511 | 144.53 | 5.3909 | 1.2184× | 4.5841× |
| screening/adapted | fusion_svd2_from_r56 | 17,128 | 119.034 | 143.89 | 5.3760 | 1.2130× | 4.5640× |
| screening/adapted | fusion_svd4_from_r56 | 17,128 | 119.099 | 143.81 | 5.3751 | 1.2123× | 4.5615× |
| heldout/adapted / seed 43 | draft_r3 | 19,070 | 128.402 | 148.52 | 5.4954 | 1.2111× | 4.7146× |
| heldout/adapted | draft_svd1_from_r3 | 19,070 | 128.861 | 147.99 | 5.4561 | 1.2068× | 4.6978× |
| heldout/adapted / seed 44 | draft_r3 | 19,070 | 129.191 | 147.61 | 5.4730 | 1.2037× | 4.6858× |
| heldout/adapted | draft_r3 | 19,070 | 129.247 | 147.55 | 5.4827 | 1.2032× | 4.6838× |
| heldout/adapted / seed 44 | fusion_r56 | 19,070 | 129.372 | 147.40 | 5.4455 | 1.2020× | 4.6792× |
| heldout/adapted | fusion_r56 | 19,070 | 129.393 | 147.38 | 5.4650 | 1.2019× | 4.6785× |
| heldout/adapted | fusion_svd2_from_r56 | 19,070 | 129.542 | 147.21 | 5.4601 | 1.2005× | 4.6731× |
| heldout/adapted / seed 44 | fusion_svd2_from_r56 | 19,070 | 129.870 | 146.84 | 5.4551 | 1.1974× | 4.6613× |
| heldout/adapted / seed 43 | fusion_r56 | 19,070 | 130.045 | 146.64 | 5.4384 | 1.1958× | 4.6550× |
| heldout/adapted / seed 43 | fusion_svd2_from_r56 | 19,070 | 130.097 | 146.58 | 5.4317 | 1.1953× | 4.6532× |
| heldout/adapted | fusion_svd1_from_r56 | 19,070 | 133.520 | 142.83 | 5.2813 | 1.1647× | 4.5339× |
| screening/adapted | fusion_svd56_from_mapper | 17,128 | 135.541 | 126.37 | 4.6253 | 1.0653× | 4.0081× |
| screening/adapted | Original | 17,128 | 144.389 | 118.62 | 4.3605 | 1.0000× | 3.7625× |
| heldout/adapted | original | 19,070 | 155.512 | 122.63 | 4.4771 | 1.0000× | 3.8927× |
| heldout/adapted | fusion_tail_after2 | 19,070 | 155.828 | 122.38 | 4.4918 | 0.9980× | 3.8848× |
| screening/adapted | AR | 17,128 | 543.265 | 31.53 | — | 0.2658× | 1.0000× |
| heldout/adapted | AR | 19,070 | 605.364 | 31.50 | — | 0.2569× | 1.0000× |
| heldout/base | draft_r3 | 19,918 | 117.218 | 169.92 | 5.5985 | 1.2024× | 4.5747× |
| heldout/base | fusion_r56 | 19,918 | 118.176 | 168.55 | 5.5537 | 1.1926× | 4.5376× |
| heldout/base | original | 19,918 | 140.938 | 141.32 | 4.6225 | 1.0000× | 3.8048× |
| heldout/base | AR | 19,918 | 536.241 | 37.14 | — | 0.2628× | 1.0000× |

Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.

| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |
|---|---:|---:|---:|---:|---:|---|
| full/draft_r12 | 3,440,640 | 1536 | 2 | 218.514 | 0.1214 | 2.000676 → 1.689013 → 1.646198 |
| full/draft_r3 | 860,160 | 1536 | 2 | 223.984 | 0.1244 | 2.139692 → 1.758259 → 1.718130 |
| full/draft_r6 | 1,720,320 | 1536 | 2 | 219.958 | 0.1222 | 2.062833 → 1.719659 → 1.680087 |
| full/fusion_full | 32,768,000 | 1536 | 2 | 188.124 | 0.1045 | 1.868230 → 1.647486 → 1.594870 |
| full/fusion_r112 | 1,720,320 | 1536 | 2 | 175.121 | 0.0973 | 2.000636 → 1.767849 → 1.742048 |
| full/fusion_r224 | 3,440,640 | 1536 | 2 | 172.974 | 0.0961 | 1.959222 → 1.754421 → 1.725869 |
| full/fusion_r56 | 860,160 | 1536 | 2 | 179.799 | 0.0999 | 2.049910 → 1.785690 → 1.757877 |
| seed 43/draft_r3 | 860,160 | 1536 | 2 | 225.234 | 0.1251 | 2.149043 → 1.751851 → 1.730815 |
| seed 43/fusion_r56 | 860,160 | 1536 | 2 | 181.822 | 0.1010 | 2.062332 → 1.776181 → 1.767528 |
| seed 44/draft_r3 | 860,160 | 1536 | 2 | 222.955 | 0.1239 | 2.138006 → 1.744472 → 1.722201 |
| seed 44/fusion_r56 | 860,160 | 1536 | 2 | 180.033 | 0.1000 | 2.064461 → 1.777524 → 1.765326 |

## Compression and functional interpretation

Rank56→rank 2 retains99.926% of raw FP32 update energy,99.43% of its source's latency reduction and80.95% of the full mapper reference's reduction on the held-out adapted target. It stores30,720 FP32 factor parameters (123,024 bytes including metadata) but requires the860,160-parameter source fit. Removing the leading two directions gives tau 4.492 and0.998× native speed. Per-projection rank 1 compression of body-r3 stores286,720 factors,9.33× more, and gives 1.207× native speed. All timings use merged weights; no dynamic serving-memory saving is measured.

| Compression source | Retained rank | Squared update energy |
|---|---:|---:|
| Direct full fusion, BF16 weight difference |56|63.234%|
| Fusion-r56, raw FP32 factors |2|99.926%|
| Fusion-r56, raw FP32 factors |4|99.995%|
| Five full maps, folded BF16 weight difference |56|88.706%|

The last row retains more weight energy than direct-full fusion yet loses much more acceptance. Weight energy alone is insufficient to select functional compression rank. FP32-factor and BF16-difference spectra are different measurements.

Across seeds42/43/44, mean±sample-SD acceptance is5.450±0.014 for fusion-r56,5.484±0.011 for body-r3, and5.449±0.015 for compressed fusion-r2. Speedup ranges are1.196–1.202×,1.203–1.211× and1.195–1.200×. Rank2 left/right principal-angle cosines span0.965–0.988. Data order and timing controls are shared, so these are training-seed diagnostics, not independent hardware-repeat variance.

The same math-trained fusion improves the base target from tau 4.622 to5.554 (1.193× speedup). That supports workload adaptation and prevents attributing the entire gain to LoRA repair. The conditioning interface changes the frozen draft's activations and predictions under hard-token supervision; it is not feature reconstruction alone. These results do not establish universal rank 2 sufficiency or a production multi-adapter serving advantage.

## Cost and application calculation

The study uses 3.870 actual GPU-hours; the seven principal fit loops use 0.766 GPU-hours. Total job-span time is95m46s, including stage gaps; conservative rounded charge4.683 GPU-hours. Fit times exclude setup and serialization/export. Four GPUs maximum in aggregate.

A source-fit rank 2 adapter uses an estimated2,077 GPU-seconds for shared generation(1,212), dense capture(448), fitting allocation(412), and compression(5). At0.2029 seconds saved per comparable request, these components amortize after approximately 10,237 requests. This excludes scientific validation/evaluation and deployment costs. For a baseline application fraction f spent in these LLM calls,

$$
R_{v|s}=\frac{T_0-T_v}{T_0-T_s},\qquad
N_{break-even}=\frac{C_{adaptation}}{(T_0-T_v)/128},\qquad
S_{app}=\frac1{(1-f)+f/S_{LLM}}.
$$

An LLM speedup1.200× gives application speedup1.154× at f=0.8 and1.091× at f=0.5. Saturated throughput, dynamic switching overhead and resident-memory savings are unmeasured. Full geometry, spectra, gain-retention and amortization records are under the rank backing directory's `results/`.

## Reproduction and metric records

The [canonical code collection](../experiments/dflash_lora/README.md) groups this study's method sources under `src/rank/` and the shared vLLM implementation under `src/runtime/`. Source hashes, dataset/prompt contracts and raw-measurement identities are pinned in `provenance/`; `artifacts/rank/` links the executable backing directory and retained tensors/checkpoints.

[Complete metric CSV](../experiments/dflash_lora/results/metrics.csv) and [training CSV](../experiments/dflash_lora/results/training.csv) include all final rows, accepted/proposed token counts, verification iterations, draft-only means, acceptance rates, finish counts, fitting parameters/steps/losses, and available setup/memory measurements. The JSON also includes paired prompt intervals and available per-position counts. Shared controls are identified by identical source paths; they are not independent timing repetitions. Metrics not recorded are left unavailable.
