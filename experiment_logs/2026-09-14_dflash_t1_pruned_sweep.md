# T1: reconstruction coverage, interface capacity and deployment

**Status: stopped by user.** Training is complete; unfinished evaluation/serving cohorts were stopped. Missing measurements are not estimated or filled with diagnostic timings. T2/T3/T4 remain paused.

Selected practical five-map recipe: **MSE50,8,192 examples,three epochs,LR1e-3**, final checkpoint. Selection compares the recorded recipes, including their different learning rates. It does not establish that MSE dominates token objectives under every optimizer or initialization.

The16k MSE50 endpoint is reused from the completed matching fit; no new16k training is charged. The three LoRA coverage rows are companion experiments, not cross-size T1 variants.

[Raw/current result files](../experiments/dflash_mse100_20260914/results/) · [Reproduction method](../experiments/dflash_mse100_20260914/method.md)

## T1 pruned sweep: method and interpretation

This is the current T1 study, transferring the Qwen3-4B DFlash drafter to the frozen Qwen3-8B target. T2/T3/T4 are outside the active scope. Training and standalone evaluation use the pinned Transformers/SpecForge components; the production concurrency experiment uses vLLM and has a separate table. Results remain provisional until the outstanding full evaluations and output audits finish.

### Models and the interface

The target supplies five hidden vectors $h_i\in\mathbb{R}^{4096}$. The source drafter expects five vectors of width 2,560. Both use selected zero-based target-layer IDs `[1, 9, 17, 25, 33]`. The original source fusion matrix is $F\in\mathbb{R}^{2560\times12800}$; write its five column blocks as $F_i\in\mathbb{R}^{2560\times2560}$.

The main architecture learns five bias-free maps $W_i\in\mathbb{R}^{2560\times4096}$:

$$
\widehat c=N\!\left(\sum_{i=1}^{5}F_iW_i h_i\right).
$$

$N$ is the source drafter's original RMSNorm, with its gain and epsilon frozen. The source drafter body, source token embeddings and source vocabulary head also remain frozen. The 8B target performs verification. The 4B transformer is needed for paired training features, not during mapped inference.

Each $W_i$ starts from independently drawn Xavier-uniform entries using the seeded generator (seed42). There is no learned or identity initialization: these maps are rectangular. For inference, export a single fusion matrix $[F_1W_1,\ldots,F_5W_5]$ where the blocks are concatenated **horizontally**. This is a $2560\times20480$ matrix. All mappings and the fusion are linear, so the extra matrix products can be folded before inference; the original RMSNorm remains afterward. Export uses BF16.

| Architecture | What is trained | Initialization | Parameters |
|---|---|---|---:|
| Five maps | Five separate $W_i$; frozen $F$ | Xavier-uniform maps | 52,428,800 |
| Direct fusion | One $G\in\mathbb{R}^{2560\times20480}$ | $G_0=[F_1W_{0,1},\ldots,F_5W_{0,5}]$ | 52,428,800 |
| BA28 / BA56 / BA128 | Each full map is $W_i=B_iA_i$ | Rank-$r$ SVD approximation of $W_{0,i}$, splitting singular values equally between factors | 931,840 / 1,863,680 / 4,259,840 |
| Joint map | $J\in\mathbb{R}^{12800\times20480}$ before frozen $F$ | Block diagonal of the five initial maps | 262,144,000 |
| Native body-LoRA128 | LoRA on attention and MLP projections in the **8B-native drafter** | PEFT initialization; rank128, alpha256, dropout0 | 48,496,640 |

BA is a low-rank **replacement of each whole map**, not a low-rank residual added to a retained full map. Its rank truncation changes its starting function. Direct fusion keeps the initial folded function but does not constrain subsequent training to the five-map factorization. Joint mapping starts with separate branches but can learn cross-layer connections. The native-body control uses a different pretrained backbone, retains its native frozen fusion/embeddings/head, and must not be presented as an interface-only comparison within the 4B drafter.

### Data, coverage and training loop

All T1 fits reuse the audited saved 8B-generated cohort of16,384 unique sequences. The4k/8k/16k sizes are the first4,096/8,192/16,384 entries of that fixed order, not fresh generated cohorts. Training responses have a4,096-token generation cap; sequences can end earlier. Source and target Transformers perform causal teacher-forced passes over the **same saved prompt and response token IDs**. No independent 4B response is generated.

The authoritative cohort preserves each ID, token hash, source row ID and original shard hashes. The present normalized cohort does not itself name a public dataset revision; that source-dataset attribution must be reconciled from original generation metadata before claiming a complete from-scratch public-data reproduction. Saved-token reproduction is pinned independently by the cohort and token hashes.

MSE50 keeps $\lceil n_p/2\rceil$ prompt positions and $\lceil n_r/2\rceil$ response positions, sampled separately without replacement. Seeds depend on the saved sequence's token hash and segment. Sampling is fixed across epochs. MSE100 keeps every valid prompt and response position, including the final token. Padding is excluded in both. Full hidden states are processed causally before positions are selected; sparse persistence does not mean independently encoding isolated tokens.

Token-objective training uses the cached full target context and32 sampled valid block anchors per example. Each block contains one clean anchor followed by15 masked positions. Only response labels are supervised; preceding prompt hidden states remain context. Context attention cannot see target states at or after the anchor, and separate draft blocks cannot attend to one another. Within-block draft attention is bidirectional. Labels at offset $j$ are the saved target token at the anchor plus $j$, for $j=1,\ldots,15$.

All current T1 fits use three epochs, final checkpoint, two GPUs, two examples per GPU per microbatch, and two accumulation microbatches: eight examples per optimizer update. There are1,536 updates at4k,3,072 at8k and6,144 at16k. Each epoch uses a deterministic shuffle with seed42 plus epoch index. AdamW has zero weight decay; gradient norm is clipped at1. Learning rate warms up over5% of updates and follows cosine decay. MSE uses LR$10^{-3}$; AUF and decaying CE use LR$10^{-4}$. Therefore these are **recipe comparisons**, not losses isolated at one common learning rate.

Trainable parameters and MSE reconstruction calculations are FP32; cached features and exports are BF16. Token-objective draft computation uses BF16 autocast with the frozen vocabulary head. Reported fit time excludes feature collection, model setup, interface initialization and export; those costs must remain separate from end-to-end adaptation cost.

### Exact losses

For a predicted feature $u$ and reference $v$, define

$$
D(u,v)=\frac{\|u-v\|_2^2}{\|v\|_2^2+10^{-6}}.
$$

For saved example $b$ and selected token position $t$, $y_{bti}$ is the paired 4B feature, and $h_{bti}$ is its8B counterpart. The MSE loss is

$$
\ell_{bt}=\frac15\sum_{i=1}^{5}D(W_i h_{bti},y_{bti})+
D\!\left(N\!\left(\sum_i F_iW_i h_{bti}\right),N\!\left(\sum_i F_i y_{bti}\right)\right),
$$

$$
L_{\mathrm{MSE}}=\frac1B\sum_{b=1}^{B}\frac{1}{|S_b|}\sum_{t\in S_b}\ell_{bt}.
$$

Each example gets equal weight after averaging over its own selected positions. This is not a single token-weighted average over all sequences. MSE backpropagation ends at the interface/context reconstruction; it does not traverse the drafter transformer or vocabulary prediction.

For either token objective, let $q_{baj}(x_{b,a+j})$ be the drafter probability assigned to the saved token at offset $j$ of anchor $a$. Let $m_{baj}$ indicate a valid supervised label. The microbatch loss is

$$
L(w)=-\frac{\sum_{b,a}\sum_{j=1}^{15}m_{baj}w_{baj}\log q_{baj}(x_{b,a+j})}{\sum_{b,a}\sum_{j=1}^{15}m_{baj}w_{baj}}.
$$

For the upstream DFlash decaying CE objective,

$$
w_{baj}=\exp\!\left(-\frac{j-1}{7}\right).
$$

For AUF, let $r_{bak}$ be1 when the current argmax at valid offset $k$ matches its saved label (invalid positions do not terminate support). Then

$$
w_{baj}=\prod_{k=1}^{j-1}r_{bak}.
$$

The empty product for $j=1$ is1. Thus AUF includes every correct leading token **and the first wrong token**, dropping later positions. The support calculation is detached from gradients and recomputed from current predictions. This is the repository's AUF formula implementation on top of pinned SpecForge; it is not claimed to be author-released AUF code. Neither objective here combines AUF with a decaying tail.

Full-vocabulary CE is computed in two-block chunks. Numerators and denominators are accumulated across those chunks before microbatch reduction. Across two GPUs and two accumulation microbatches, gradients correspond to the average of four locally normalized losses:

$$
L_{\mathrm{step}}=\frac14\sum_{g=1}^{2}\sum_{u=1}^{2}L_{g,u}.
$$

This differs from one global token-weighted reduction when valid support counts vary. Fusion, BA, joint and native-body controls use the same AUF/decay contracts; only the trainable parameters and associated backbone change.

### Evaluation and scope of claims

Standalone evaluation uses128 fixed prompts each from MATH test, GSM8K test, pinned LiveCodeBench releases and UltraFeedback-derived single-turn instructions. These are not HumanEval or MT-Bench. Use the saved nonthinking prompt IDs, greedy decoding, natural EOS and a2,048-token response cap. No new checkpoint is selected from a development evaluation. The confirmation prompts have nevertheless been used for recipe selection in this sweep; their original name does not make the current comparison an untouched statistical confirmation.

Standalone TPS is the arithmetic mean of per-request output tokens divided by request latency. Pooled acceptance is total runtime-reported emitted tokens divided by verification steps, including correction/bonus tokens. Latency speedup is summed reference request time divided by summed candidate request time. These are different statistics. EAGLE uses its pinned Transformers tree implementation and its separately documented emitted/verification accounting.

BF16 AR and speculative execution can select different tokens around numerical ties. Individual small-check discrepancies were reproduced and traced to target argmax differences; this qualifies standalone comparisons and is not proof of universal bitwise AR equivalence. Full probe outputs are additionally compared against their matching unmodified control. No speed table should silently substitute a small check for a full-output comparison.

P5 serves the fixed512-request mixture at concurrency1/4/8/16/32 for AR, native DFlash, mapped DFlash and native vLLM EAGLE. It uses pinned BF16 vLLM FLASH_ATTN, upstream batch-invariant operations, compilation disabled and full CUDA graphs. Prefix caching is enabled and reset before measurement; warmup is excluded. This is an explicit runtime configuration, not the original compiled-mode timing setup. The actual uninstrumented server must reproduce reviewed small outputs before each full pass. Report aggregate throughput and matched-concurrency speedups separately from mean request TPS; report TTFT and latency quantiles. Memory snapshots are not a measured peak. Full-cohort agreement and absence of timed JIT are required before accepting comparative results.

### Reading the mechanisms

Geometry describes MSE50/AUF/decay8k checkpoints on64 training examples and7,090 sampled positions (2,994 prompt,4,096 response). Activation energy is uncentered and includes any constant correction. It is not variance explained after mean subtraction.

Live interventions use the AUF parent, not the selected MSE parent. Delta compression truncates each $W_i-W_{0,i}$; branch restoration replaces one trained map with its initializer. Radial/perpendicular splits are relative to the initial fused context before RMSNorm, with a matched hook control. Subspace removal eliminates either the leading32 right-singular directions of $F_i(W_i-W_{0,i})$ or32 random directions per branch. The latter is rank-matched, not energy-matched.

The selected Code confirmation compares unmodified, leading-direction removal and random removal on the same node. Its results must be measured, not inferred from Math. Negative results remain evidence: this AUF parent is slower than the native drafter, so a percentage of "native speedup retained" would be misleading. Report direct parent-relative speed, latency and acceptance instead.

The complete saved-output audit is reported separately. Completed DFlash variants so far match native DFlash on all128 prompts per cohort, but native DFlash and AR differ on a substantial subset. Small-check target-logit traces explain particular events only. Until the full AR differences are resolved, AR TPS ratios are descriptive timing measurements, not certified same-output acceleration; native-relative comparisons retain their explicit full-output agreement evidence.

## T1 baseline and initializer controls

All complete128-prompt cohorts use the same base8B target and standalone Transformers runtime. Initial means an untrained Xavier-initialized five-map interface with the frozen4B drafter; it is not an untrained target. AR ratios are descriptive when outputs differ; native-relative comparisons have explicit output agreement counts. No training time is charged for these controls.

| Task | Method | Mean TPS | Acceptance | TPS ratio / native | Observed TPS ratio / AR | Exact / native | Exact / AR |
|---|---|---:|---:|---:|---:|---:|---:|
| math | ar | 37.8373 | 1.0000 | 0.1722 | 1.0000 | 41 | 128 |
| math | native | 219.7874 | 8.2108 | 1.0000 | 5.8087 | 128 | 41 |
| gsm | ar | 37.7622 | 1.0000 | 0.2122 | 1.0000 | 62 | 128 |
| gsm | native | 177.9411 | 6.4788 | 1.0000 | 4.7121 | 128 | 62 |
| code | ar | 37.4970 | 1.0000 | 0.2473 | 1.0000 | 32 | 128 |
| code | native | 151.6250 | 5.6441 | 1.0000 | 4.0437 | 128 | 32 |
| chat | ar | 35.0880 | 1.0000 | 0.3920 | 1.0000 | 22 | 128 |
| chat | native | 89.5033 | 3.3236 | 1.0000 | 2.5508 | 128 | 22 |

8/12 complete control cohorts.

- math / initial: pending (53/128 saved).
- gsm / initial: pending (109/128 saved).
- code / initial: pending (0/128 saved).
- chat / initial: pending (0/128 saved).

## T1 recipe comparison: 4k and 8k

Three epochs, frozen draft body, five maps; 128 prompts per workload. AUF and decaying CE use 32 block anchors at LR 1e-4. MSE uses the stated fraction of prompt plus response tokens at LR 1e-3. This compares training recipes, not losses at a common learning rate. Acceptance includes the correction/bonus token.

Each workload cell is **speedup versus native / pooled accepted length**. The geometric mean weights the four workloads equally; it is a comparison summary, not measured mixed-traffic throughput. Missing cells are pending, never treated as zero.

| Recipe | Examples | Fit min | Math | GSM8K | Code | Chat | Geomean × native |
|---|---:|---:|---:|---:|---:|---:|---:|
| AUF | 4096 | 13.29 | 0.7741× / 6.017 | 0.7415× / 4.580 | 0.3180× / 1.910 | 0.4687× / 1.532 | 0.5408 |
| DFlash decay CE | 4096 | 13.02 | 0.7912× / 6.151 | 0.7585× / 4.750 | 0.3324× / 2.000 | 0.4823× / 1.576 | 0.5569 |
| MSE 50% | 4096 | 9.56 | 0.9764× / 7.969 | 0.9422× / 6.165 | 0.7522× / 4.422 | 0.8096× / 2.662 | 0.8652 |
| MSE 100% | 4096 | 18.30 | 0.9971× / 7.971 | 0.9797× / 6.187 | 0.7785× / 4.434 | 0.8537× / 2.681 | 0.8977 |
| AUF | 8192 | 31.64 | 0.8837× / 6.892 | 0.9107× / 5.677 | 0.3850× / 2.346 | 0.5578× / 1.767 | 0.6447 |
| DFlash decay CE | 8192 | 28.24 | 0.8858× / 6.947 | 0.9187× / 5.693 | 0.4060× / 2.449 | 0.5733× / 1.812 | 0.6597 |
| MSE 50% | 8192 | 17.79 | 0.9986× / 7.978 | 0.9753× / 6.257 | 0.8322× / 4.691 | 0.8882× / 2.812 | 0.9211 |
| MSE 100% | 8192 | 53.90 | 0.9979× / 7.999 | 0.9901× / 6.224 | 0.8283× / 4.697 | 0.8914× / 2.819 | 0.9241 |

Selected practical five-map recipe: **MSE50, 8,192 examples, three epochs, LR 1e-3**, final checkpoint. MSE100 gives nearly identical acceptance at about three times the 8k fitting time. Reuse the already completed matching 16k MSE50 result; no new 16k fit is scheduled. The authorized architecture controls retain AUF/decaying CE at LR 1e-4, using the common 8k/three-epoch schedule. Selection on these benchmarks is exploratory, not an independent held-out confirmation.

## Complete-token MSE results

Only complete 128-prompt cohorts appear below. All comparisons use the same prompt IDs and established MSE50 controls. Mean request TPS and summed-latency ratios are different statistics; output differences can affect latency ratios. Representative checks alone do not prove full-cohort token equivalence. T1 AR ratios are descriptive timing ratios; full standalone AR outputs differ from native DFlash and are not certified identical-output acceleration. The native-relative comparisons have a separate full-output audit.

| Fit | Task | Mean TPS | × native (TPS) | × native (latency) | Observed AR TPS ratio | × MSE50 (TPS) | Acceptance | MSE50 acceptance | Fit min | GPU h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1_mse100_n4096_e3_lr0.001 | math | 219.1429 | 0.9971 | 0.9994 | 5.7917 | 1.0211 | 7.9711 | 7.9689 | 18.30 | 0.6101 |
| T1_mse100_n4096_e3_lr0.001 | gsm | 174.3330 | 0.9797 | 0.9855 | 4.6166 | 1.0399 | 6.1869 | 6.1646 | 18.30 | 0.6101 |
| T1_mse100_n4096_e3_lr0.001 | code | 118.0456 | 0.7785 | 0.8108 | 3.1481 | 1.0350 | 4.4341 | 4.4222 | 18.30 | 0.6101 |
| T1_mse100_n4096_e3_lr0.001 | chat | 76.4124 | 0.8537 | 0.8340 | 2.1777 | 1.0545 | 2.6811 | 2.6619 | 18.30 | 0.6101 |
| T1_mse100_n8192_e3_lr0.001 | math | 219.3158 | 0.9979 | 1.0039 | 5.7963 | 0.9993 | 7.9994 | 7.9776 | 53.90 | 1.7967 |
| T1_mse100_n8192_e3_lr0.001 | gsm | 176.1834 | 0.9901 | 0.9961 | 4.6656 | 1.0152 | 6.2244 | 6.2568 | 53.90 | 1.7967 |
| T1_mse100_n8192_e3_lr0.001 | code | 125.5835 | 0.8283 | 0.8562 | 3.3492 | 0.9953 | 4.6968 | 4.6912 | 53.90 | 1.7967 |
| T1_mse100_n8192_e3_lr0.001 | chat | 79.7790 | 0.8914 | 0.8749 | 2.2737 | 1.0036 | 2.8186 | 2.8125 | 53.90 | 1.7967 |
| lora_math_mse100 | math | 124.7985 | 0.9817 | 0.9849 | 3.2155 | 0.9709 | 4.4696 | 4.4665 | 0.57 | 0.0190 |
| lora_kicad_mse100 | kicad | 196.8256 | 1.2050 | 1.2321 | 5.1228 | 1.0122 | 7.2064 | 7.2083 | 6.36 | 0.2120 |
| lora_nanocoder_mse100 | nanocoder | 148.1504 | 0.9863 | 0.9886 | 3.7980 | 1.0093 | 4.9742 | 4.9573 | 0.62 | 0.0208 |

T1 4k MSE100 was evaluated on node09; its MSE50/native controls came from node08. Both use L40S GPUs and the pinned benchmark, but these are separate timing passes, not a repeat-controlled timing comparison. Do not attribute small throughput differences solely to coverage. Acceptance counters and saved output comparisons are reported separately.

### Training

| Fit | Examples | Epochs | Updates | Minutes | GPU hours |
|---|---:|---:|---:|---:|---:|
| T1_mse100_n4096_e3_lr0.001 | 4096 | 3 | 1536 | 18.30 | 0.6101 |
| T1_mse100_n8192_e3_lr0.001 | 8192 | 3 | 3072 | 53.90 | 1.7967 |
| lora_math_mse100 | 4096 | 1 | 512 | 0.57 | 0.0190 |
| lora_kicad_mse100 | 4096 | 1 | 512 | 6.36 | 0.2120 |
| lora_nanocoder_mse100 | 4096 | 1 | 512 | 0.62 | 0.0208 |

### LoRA MSE coverage results — completed 14 September

All fits use the same active LoRA target, 4,096 examples, one epoch, 512 updates, LR $10^{-4}$, and 32,768,000 trainable parameters. The 50% and 100% variants cover prompt **and** response positions. Evaluation is 128 prompts/domain with caps 2,048 / 8,192 / 2,048 for GSM8K / KiCad / NanoCoder. Acceptance includes the correction/bonus token. Fitting excludes feature extraction, setup, export and evaluation.

| Domain | Coverage | Mean tok/s | × native | Gain/native | Change/AUF | Observed × AR | Acceptance | Fit seconds | Fit GPU h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 50% | 128.54 | 1.0111 | +1.11% | -26.51% | 3.312 | 4.4665 | 24.00 | 0.0133 |
| math | 100% | 124.80 | 0.9817 | -1.83% | -28.65% | 3.215 | 4.4696 | 34.12 | 0.0190 |
| kicad | 50% | 194.45 | 1.1905 | +19.05% | -37.19% | 5.061 | 7.2083 | 181.75 | 0.1010 |
| kicad | 100% | 196.83 | 1.2050 | +20.50% | -36.42% | 5.123 | 7.2064 | 381.61 | 0.2120 |
| nanocoder | 50% | 146.78 | 0.9772 | -2.28% | -9.57% | 3.763 | 4.9573 | 29.13 | 0.0162 |
| nanocoder | 100% | 148.15 | 0.9863 | -1.37% | -8.73% | 3.798 | 4.9742 | 37.45 | 0.0208 |

Full coverage leaves acceptance almost unchanged relative to 50%. KiCad retains approximately 20% mean-throughput gain over native DFlash; GSM8K and NanoCoder remain near native performance. These are separate timing passes, so small differences do not establish a reliable coverage benefit. MSE100 and MSE50 produce identical outputs on all 128 prompts per domain (384 total); this is not an AR-equivalence certificate. AR ratios are descriptive timings. Comparisons with AUF also differ in feature backend and supervision structure, and do not isolate the loss alone.

## Selected T1 architecture results

Five-W AUF, decay CE, MSE50 and MSE100 reuse the completed 8k/three-epoch fits. Native DFlash is the 1× reference. Rows are grouped by task and sorted by native TPS ratio, highest first. MSE uses LR 1e-3; AUF/decay uses LR 1e-4. These are recipe comparisons, not a matched-learning-rate loss comparison.

Only complete 128-prompt cohorts appear. All rows use the base Qwen3-8B target. Source-drafter interfaces and native-drafter body controls are different backbones. Ratios use the matching previously measured native/AR controls; separate timing passes and BF16 execution differences remain qualifications. AR columns are observed TPS ratios, not certified identical-output speedups; see the full saved-output audit. Native-relative output agreement is reported explicitly.

| Cell | Task | TPS | × native | AR TPS ratio | Latency speedup × native | Emitted / verification | Fit min | Exact/native | Exact/AR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1_selected_body128_auf_n8192_e3 | math | 230.8243 | 1.0502 | 6.1004 | 1.0504 | 8.6097 | 31.79 | 128 | 41 |
| T1_selected_body128_decay7_n8192_e3 | math | 226.1528 | 1.0290 | 5.9770 | 1.0273 | 8.4241 | 31.78 | 128 | 41 |
| Native DFlash (reference) | math | 219.7874 | 1.0000 | 5.8087 | 1.0000 | 8.2108 | no fit | 128 | 41 |
| Five-W — MSE50 | math | 219.4753 | 0.9986 | 5.8005 | 1.0032 | 7.9776 | 17.79 | 128 | 41 |
| Five-W — MSE100 | math | 219.3158 | 0.9979 | 5.7963 | 1.0039 | 7.9994 | 53.90 | 128 | 41 |
| T1_selected_joint_decay7_n8192_e3 | math | 195.2239 | 0.8882 | 5.1596 | 0.8746 | 6.9644 | 33.29 | 128 | 41 |
| Five-W — decay CE | math | 194.6915 | 0.8858 | 5.1455 | 0.8689 | 6.9474 | 28.24 | 128 | 41 |
| Five-W — AUF | math | 194.2206 | 0.8837 | 5.1330 | 0.8645 | 6.8923 | 31.64 | 128 | 41 |
| T1_selected_joint_auf_n8192_e3 | math | 193.3218 | 0.8796 | 5.1093 | 0.8673 | 6.9562 | 36.40 | 128 | 41 |
| T1_selected_ba128_decay7_n8192_e3 | math | 149.9202 | 0.6821 | 3.9622 | 0.6564 | 5.2374 | 24.06 | 128 | 41 |
| T1_selected_ba128_auf_n8192_e3 | math | 143.0149 | 0.6507 | 3.7797 | 0.6274 | 4.9728 | 29.49 | 128 | 41 |
| T1_selected_ba56_decay7_n8192_e3 | math | 119.0842 | 0.5418 | 3.1473 | 0.5211 | 4.2197 | 24.61 | 128 | 41 |
| T1_selected_ba56_auf_n8192_e3 | math | 109.9603 | 0.5003 | 2.9061 | 0.4765 | 3.7969 | 25.22 | 128 | 41 |
| T1_selected_ba28_decay7_n8192_e3 | math | 93.2439 | 0.4242 | 2.4643 | 0.4070 | 3.2391 | 28.12 | 128 | 41 |
| T1_selected_ba28_auf_n8192_e3 | math | 82.5736 | 0.3757 | 2.1823 | 0.3621 | 2.8760 | 29.76 | 128 | 41 |
| T1_selected_fusion_decay7_n8192_e3 | math | 80.2527 | 0.3651 | 2.1210 | 0.3530 | 2.8394 | 27.68 | 128 | 41 |
| T1_selected_fusion_auf_n8192_e3 | math | 80.1810 | 0.3648 | 2.1191 | 0.3537 | 2.8402 | 26.90 | 128 | 41 |
| T1_native_EAGLE3 | math | 72.1780 | 0.3284 | 1.9076 | 0.3421 | 3.6199 | external checkpoint | 24 | 26 |
| T1_selected_body128_auf_n8192_e3 | gsm | 194.8627 | 1.0951 | 5.1603 | 1.0958 | 7.0986 | 31.79 | 128 | 62 |
| T1_selected_body128_decay7_n8192_e3 | gsm | 187.6579 | 1.0546 | 4.9695 | 1.0519 | 6.8111 | 31.78 | 128 | 62 |
| Native DFlash (reference) | gsm | 177.9411 | 1.0000 | 4.7121 | 1.0000 | 6.4788 | no fit | 128 | 62 |
| Five-W — MSE100 | gsm | 176.1834 | 0.9901 | 4.6656 | 0.9961 | 6.2244 | 53.90 | 128 | 62 |
| Five-W — MSE50 | gsm | 173.5459 | 0.9753 | 4.5958 | 0.9823 | 6.2568 | 17.79 | 128 | 62 |
| Five-W — decay CE | gsm | 163.4700 | 0.9187 | 4.3289 | 0.9116 | 5.6926 | 28.24 | 128 | 62 |
| Five-W — AUF | gsm | 162.0495 | 0.9107 | 4.2913 | 0.9053 | 5.6773 | 31.64 | 128 | 62 |
| T1_native_EAGLE3 | gsm | 75.5792 | 0.4247 | 2.0014 | 0.4492 | 3.6926 | external checkpoint | 52 | 46 |
| T1_selected_body128_auf_n8192_e3 | code | 155.3287 | 1.0244 | 4.1424 | 1.0369 | 5.8636 | 31.79 | 128 | 32 |
| T1_selected_body128_decay7_n8192_e3 | code | 153.8642 | 1.0148 | 4.1034 | 1.0164 | 5.7508 | 31.78 | 128 | 32 |
| Native DFlash (reference) | code | 151.6250 | 1.0000 | 4.0437 | 1.0000 | 5.6441 | no fit | 128 | 32 |
| Five-W — MSE50 | code | 126.1823 | 0.8322 | 3.3651 | 0.8581 | 4.6912 | 17.79 | 128 | 32 |
| Five-W — MSE100 | code | 125.5835 | 0.8283 | 3.3492 | 0.8562 | 4.6968 | 53.90 | 128 | 32 |
| T1_selected_joint_decay7_n8192_e3 | code | 70.9838 | 0.4682 | 1.8931 | 0.5178 | 2.8271 | 33.29 | 128 | 32 |
| T1_selected_joint_auf_n8192_e3 | code | 68.2183 | 0.4499 | 1.8193 | 0.5004 | 2.7418 | 36.40 | 128 | 32 |
| T1_native_EAGLE3 | code | 63.8810 | 0.4213 | 1.7036 | 0.4656 | 3.3384 | external checkpoint | 27 | 34 |
| Five-W — decay CE | code | 61.5596 | 0.4060 | 1.6417 | 0.4484 | 2.4489 | 28.24 | 128 | 32 |
| Five-W — AUF | code | 58.3696 | 0.3850 | 1.5566 | 0.4283 | 2.3456 | 31.64 | 128 | 32 |
| T1_selected_ba128_decay7_n8192_e3 | code | 43.8303 | 0.2891 | 1.1689 | 0.3157 | 1.7185 | 24.06 | 128 | 32 |
| T1_selected_ba128_auf_n8192_e3 | code | 41.5391 | 0.2740 | 1.1078 | 0.2974 | 1.6302 | 29.49 | 128 | 32 |
| T1_selected_ba56_decay7_n8192_e3 | code | 38.7609 | 0.2556 | 1.0337 | 0.2747 | 1.4981 | 24.61 | 128 | 32 |
| T1_selected_ba56_auf_n8192_e3 | code | 37.3163 | 0.2461 | 0.9952 | 0.2623 | 1.4330 | 25.22 | 128 | 32 |
| T1_selected_ba28_decay7_n8192_e3 | code | 35.8736 | 0.2366 | 0.9567 | 0.2503 | 1.3653 | 28.12 | 128 | 32 |
| T1_selected_ba28_auf_n8192_e3 | code | 34.7612 | 0.2293 | 0.9270 | 0.2431 | 1.3335 | 29.76 | 128 | 32 |
| T1_selected_fusion_auf_n8192_e3 | code | 33.8244 | 0.2231 | 0.9021 | 0.2360 | 1.2953 | 26.90 | 128 | 32 |
| T1_selected_fusion_decay7_n8192_e3 | code | 33.6595 | 0.2220 | 0.8977 | 0.2353 | 1.2921 | 27.68 | 128 | 32 |
| T1_selected_body128_auf_n8192_e3 | chat | 91.9628 | 1.0275 | 2.6209 | 1.0202 | 3.4139 | 31.79 | 128 | 22 |
| T1_selected_body128_decay7_n8192_e3 | chat | 90.2557 | 1.0084 | 2.5723 | 1.0076 | 3.3477 | 31.78 | 128 | 22 |
| Native DFlash (reference) | chat | 89.5033 | 1.0000 | 2.5508 | 1.0000 | 3.3236 | no fit | 128 | 22 |
| Five-W — MSE100 | chat | 79.7790 | 0.8914 | 2.2737 | 0.8749 | 2.8186 | 53.90 | 128 | 22 |
| Five-W — MSE50 | chat | 79.4945 | 0.8882 | 2.2656 | 0.8733 | 2.8125 | 17.79 | 128 | 22 |
| T1_native_EAGLE3 | chat | 61.8191 | 0.6907 | 1.7618 | 0.7173 | 3.1783 | external checkpoint | 16 | 18 |
| Five-W — decay CE | chat | 51.3131 | 0.5733 | 1.4624 | 0.5603 | 1.8115 | 28.24 | 128 | 22 |
| Five-W — AUF | chat | 49.9253 | 0.5578 | 1.4229 | 0.5459 | 1.7667 | 31.64 | 128 | 22 |

EAGLE uses its pinned Transformers tree implementation. Its emitted/verification metric uses reported EOS/cap-trimmed tokens divided by upstream verification steps. Raw upstream acceptance is retained separately in JSON; all overshoot work remains timed. External pretraining cost is unknown. DFlash acceptance includes the correction/bonus token.

Fit costs below exclude feature extraction and inference. GPU-hours are summed device time for each fit; peak memory is the reported peak GPU allocation, not summed across devices. Setup and export are listed separately.

| Cell | Trainable parameters | Fit min | Fit GPU-hours | Setup s | Interface init s | Export s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1_selected_fusion_auf_n8192_e3 | 52,428,800 | 26.90 | 0.90 | 11.94 | 0.10 | 1.32 | 5.47 |
| T1_selected_ba28_auf_n8192_e3 | 931,840 | 29.76 | 0.99 | 7.24 | 1.72 | 1.01 | 4.52 |
| T1_selected_ba56_auf_n8192_e3 | 1,863,680 | 25.22 | 0.84 | 8.19 | 1.79 | 1.10 | 4.54 |
| T1_selected_ba128_auf_n8192_e3 | 4,259,840 | 29.49 | 0.98 | 10.54 | 1.77 | 1.03 | 4.59 |
| T1_selected_joint_auf_n8192_e3 | 262,144,000 | 36.40 | 1.21 | 9.59 | 0.03 | 2.05 | 9.80 |
| T1_selected_body128_auf_n8192_e3 | 48,496,640 | 31.79 | 1.06 | 8.27 | 0.00 | 1.83 | 8.58 |
| T1_selected_fusion_decay7_n8192_e3 | 52,428,800 | 27.68 | 0.92 | 8.51 | 0.09 | 1.19 | 5.47 |
| T1_selected_ba28_decay7_n8192_e3 | 931,840 | 28.12 | 0.94 | 7.05 | 1.83 | 0.90 | 4.52 |
| T1_selected_ba56_decay7_n8192_e3 | 1,863,680 | 24.61 | 0.82 | 7.00 | 1.79 | 0.92 | 4.53 |
| T1_selected_ba128_decay7_n8192_e3 | 4,259,840 | 24.06 | 0.80 | 7.52 | 1.80 | 0.87 | 4.59 |
| T1_selected_joint_decay7_n8192_e3 | 262,144,000 | 33.29 | 1.11 | 5.74 | 0.02 | 2.17 | 9.83 |
| T1_selected_body128_decay7_n8192_e3 | 48,496,640 | 31.78 | 1.06 | 10.84 | 0.00 | 1.84 | 8.58 |
| T1_sweep_auf_n8192_a32_e3 | 52,428,800 | 31.64 | 1.05 | 8.53 | 0.02 | 1.40 | 5.53 |
| T1_sweep_decay7_n8192_a32_e3 | 52,428,800 | 28.24 | 0.94 | 16.57 | 0.02 | 1.57 | 5.52 |
| T1_mse50_n8192_e3_lr0.001 | 52,428,800 | 17.79 | 0.59 | 6.58 | 0.02 | 1.39 | 3.89 |
| T1_mse100_n8192_e3_lr0.001 | 52,428,800 | 53.90 | 1.80 | 3.45 | 0.02 | 1.30 | 5.53 |

| Cell | Training complete | Completed eval tasks |
|---|---|---|
| T1_selected_fusion_auf_n8192_e3 | True | math, code |
| T1_selected_ba28_auf_n8192_e3 | True | math, code |
| T1_selected_ba56_auf_n8192_e3 | True | math, code |
| T1_selected_ba128_auf_n8192_e3 | True | math, code |
| T1_selected_joint_auf_n8192_e3 | True | math, code |
| T1_selected_body128_auf_n8192_e3 | True | math, gsm, code, chat |
| T1_selected_fusion_decay7_n8192_e3 | True | math, code |
| T1_selected_ba28_decay7_n8192_e3 | True | math, code |
| T1_selected_ba56_decay7_n8192_e3 | True | math, code |
| T1_selected_ba128_decay7_n8192_e3 | True | math, code |
| T1_selected_joint_decay7_n8192_e3 | True | math, code |
| T1_selected_body128_decay7_n8192_e3 | True | math, gsm, code, chat |
| T1_sweep_auf_n8192_a32_e3 | True | math, gsm, code, chat |
| T1_sweep_decay7_n8192_a32_e3 | True | math, gsm, code, chat |
| T1_mse50_n8192_e3_lr0.001 | True | math, gsm, code, chat |
| T1_mse100_n8192_e3_lr0.001 | True | math, gsm, code, chat |

## Selected T1 mapper geometry

These probes describe three five-map checkpoints trained on 8,192 examples for three epochs: MSE50 (LR 1e-3), AUF and decay CE (both LR 1e-4). They are not a learning-rate-controlled loss-only comparison. They use the same initial maps and frozen fusion weights.

The probe uses 64 training records and 7,090 sampled positions: 2,994 prompt and 4,096 response positions. For each record, it samples up to 64 positions from each segment of the existing 50%-coverage cache. These are training-distribution measurements, not held-out generalization estimates.

Let $h_i$ be an 8B hidden vector, $y_i$ the paired 4B hidden vector, $W_i$ its trained map, and $W_{0,i}$ its initial map. Let $F_i$ be the block of the frozen fusion matrix that consumes mapped layer $i$. Layer numbers below identify the five mapper slots (0–4).

$$
\widehat y_i=W_i h_i,\qquad \Delta W_i=W_i-W_{0,i},\qquad c_i=F_i\Delta W_i h_i.
$$

The feature error is the token average of $\|\widehat y_i-y_i\|_2^2/\max(\|y_i\|_2^2,10^{-6})$. Cosine is also averaged per token. Each segment is pooled over its sampled positions; examples with more sampled positions contribute more observations.

For context error, concatenate all five mapped vectors, apply frozen fusion and its original RMSNorm, and compare with the corresponding fused/RMS-normalized 4B vectors using the same normalized squared-error formula.

| Objective | Prompt context error | Response context error |
|---|---:|---:|
| mse | 0.216170 | 0.136147 |
| auf | 1.228544 | 0.940413 |
| decay7 | 1.189191 | 0.899731 |

Lower reconstruction error means closer agreement with the 4B representations. AUF/decay optimize token prediction, so their higher reconstruction error is not itself proof of a decoding defect. Decoding results are measured separately.

| Objective | Layer | Segment | Feature error | Source cosine |
|---|---:|---|---:|---:|
| mse | 0 | prompt | 0.060359 | 0.975595 |
| mse | 0 | response | 0.033437 | 0.984793 |
| mse | 1 | prompt | 0.191632 | 0.899016 |
| mse | 1 | response | 0.068966 | 0.965129 |
| mse | 2 | prompt | 0.192591 | 0.901045 |
| mse | 2 | response | 0.083779 | 0.957394 |
| mse | 3 | prompt | 0.191474 | 0.902611 |
| mse | 3 | response | 0.110141 | 0.944060 |
| mse | 4 | prompt | 0.180501 | 0.909023 |
| mse | 4 | response | 0.090359 | 0.954783 |
| auf | 0 | prompt | 2.742802 | 0.195425 |
| auf | 0 | response | 2.794326 | 0.214868 |
| auf | 1 | prompt | 2.859036 | 0.112855 |
| auf | 1 | response | 2.540209 | 0.120631 |
| auf | 2 | prompt | 21.592222 | 0.141729 |
| auf | 2 | response | 12.066430 | 0.175011 |
| auf | 3 | prompt | 6.882195 | 0.144134 |
| auf | 3 | response | 4.716092 | 0.226237 |
| auf | 4 | prompt | 3.814032 | 0.190191 |
| auf | 4 | response | 3.408715 | 0.266906 |
| decay7 | 0 | prompt | 2.710681 | 0.201154 |
| decay7 | 0 | response | 2.753600 | 0.220411 |
| decay7 | 1 | prompt | 2.827380 | 0.119284 |
| decay7 | 1 | response | 2.522013 | 0.126873 |
| decay7 | 2 | prompt | 21.544376 | 0.145896 |
| decay7 | 2 | response | 12.034999 | 0.179880 |
| decay7 | 3 | prompt | 6.830830 | 0.151039 |
| decay7 | 3 | response | 4.675968 | 0.234286 |
| decay7 | 4 | prompt | 3.730459 | 0.201127 |
| decay7 | 4 | response | 3.298069 | 0.278744 |

Energy retained in $k$ directions means the sum of the largest $k$ squared singular values divided by the sum of all squared singular values. Matrix energy describes weights. Activation energy instead describes the actual vectors $c_i$ on sampled inputs, after each layer’s fusion block.

The activation vectors are **not mean-centered**. Their energy includes any constant component; this is not a covariance-only or variance-explained statistic. Directions are fitted separately for each layer and segment. High activation energy at rank two does not say that rank-two truncation of the weight matrix preserves it.

| Objective | Layer | Top-2 map-update energy | Top-2 fused-update energy | Top-2 prompt correction energy | Top-2 response correction energy |
|---|---:|---:|---:|---:|---:|
| mse | 0 | 2.52% | 30.19% | 76.19% | 58.65% |
| mse | 1 | 0.81% | 5.17% | 99.96% | 55.79% |
| mse | 2 | 1.04% | 2.38% | 99.79% | 84.34% |
| mse | 3 | 0.73% | 2.42% | 98.96% | 58.04% |
| mse | 4 | 0.71% | 3.75% | 93.50% | 67.39% |
| auf | 0 | 11.62% | 48.45% | 42.54% | 43.73% |
| auf | 1 | 5.12% | 22.07% | 99.38% | 51.03% |
| auf | 2 | 4.46% | 9.23% | 97.91% | 51.68% |
| auf | 3 | 3.16% | 10.75% | 84.13% | 48.91% |
| auf | 4 | 3.63% | 16.51% | 91.39% | 84.28% |
| decay7 | 0 | 10.38% | 47.21% | 42.56% | 43.27% |
| decay7 | 1 | 4.51% | 20.11% | 99.20% | 52.15% |
| decay7 | 2 | 4.18% | 8.74% | 97.27% | 50.14% |
| decay7 | 3 | 3.09% | 10.83% | 83.44% | 47.88% |
| decay7 | 4 | 3.41% | 15.95% | 91.70% | 84.10% |

The complete rank-1/2/32/128 values, including the full-map spectrum, are in `geometry_energy.csv`. Feature measurements are in `geometry_features.csv`.

These measurements alone establish neither a speedup nor a safe compression rank. Full intervention evaluations are recorded in `probes.md`, with latency, throughput, acceptance, and output agreement against matching controls.

## Selected T1 probe measurements

Only complete 128-prompt Math cohorts appear. Ratios compare with the unmodified AUF parent on the same node; radial/perpendicular interventions instead use the matching hook control. Separate timing passes remain a limitation. Acceptance includes the correction/bonus token. Output agreement is checked over the entire cohort, not inferred from small checks.

| Intervention | Node | Control | Mean TPS | Summed request seconds | Acceptance | TPS × control | Latency speedup × control | Latency reduction | Exact outputs / 128 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| delta1 | node08 | unmodified | 29.0863 | 3112.75 | 1.0377 | 0.1489 | 0.1507 | -563.51% | 128 |
| delta2 | node09 | unmodified | 29.2849 | 3067.04 | 1.0780 | 0.1503 | 0.1534 | -551.75% | 128 |
| delta32 | node08 | unmodified | 58.2957 | 1542.19 | 2.1151 | 0.2984 | 0.3042 | -228.73% | 128 |
| delta128 | node09 | unmodified | 153.9099 | 601.05 | 5.4182 | 0.7902 | 0.7829 | -27.72% | 128 |
| radial | node08 | hook_control | 28.2457 | 3185.37 | 1.0155 | 0.1458 | 0.1484 | -573.73% | 128 |
| perpendicular | node09 | hook_control | 155.3280 | 601.45 | 5.4175 | 0.8029 | 0.7869 | -27.09% | 128 |
| fusion_remove | node08 | unmodified | 38.6362 | 2288.12 | 1.4086 | 0.1978 | 0.2050 | -387.73% | 128 |
| random_remove | node09 | unmodified | 194.4424 | 470.94 | 6.8735 | 0.9983 | 0.9993 | -0.07% | 128 |
| restore0 | node08 | unmodified | 188.0331 | 488.25 | 6.6363 | 0.9626 | 0.9608 | -4.07% | 128 |
| restore1 | node09 | unmodified | 189.0736 | 482.30 | 6.7770 | 0.9707 | 0.9757 | -2.49% | 128 |
| restore2 | node08 | unmodified | 180.0708 | 511.39 | 6.3676 | 0.9219 | 0.9174 | -9.01% | 128 |
| restore3 | node09 | unmodified | 100.1638 | 905.34 | 3.5735 | 0.5142 | 0.5198 | -92.39% | 128 |
| restore4 | node08 | unmodified | 71.1581 | 1386.93 | 2.3407 | 0.3643 | 0.3383 | -195.64% | 128 |
| unmodified | node08 | unmodified | 195.3339 | 469.13 | 6.8923 | 1.0000 | 1.0000 | 0.00% | 128 |
| hook_control | node08 | hook_control | 193.6967 | 472.79 | 6.8956 | 1.0000 | 1.0000 | 0.00% | 128 |
| unmodified | node09 | unmodified | 194.7817 | 470.59 | 6.8923 | 1.0000 | 1.0000 | 0.00% | 128 |
| hook_control | node09 | hook_control | 193.4648 | 473.26 | 6.8956 | 1.0000 | 1.0000 | 0.00% | 128 |

Latency speedup = summed control seconds / summed intervention seconds; below1 means slower. Latency reduction =100 × (1 − intervention seconds / control seconds); negative means increased latency. These are direct comparisons to the AUF parent, not percentages of native-drafter speedup retained. Matrix/activation energy alone does not establish decoding performance.

| Intervention | Node | Complete | Saved prompts |
|---|---|---|---:|
| delta1 | node08 | True | 128 |
| delta2 | node09 | True | 128 |
| delta32 | node08 | True | 128 |
| delta128 | node09 | True | 128 |
| radial | node08 | True | 128 |
| perpendicular | node09 | True | 128 |
| fusion_remove | node08 | True | 128 |
| random_remove | node09 | True | 128 |
| restore0 | node08 | True | 128 |
| restore1 | node09 | True | 128 |
| restore2 | node08 | True | 128 |
| restore3 | node09 | True | 128 |
| restore4 | node08 | True | 128 |
| unmodified | node08 | True | 128 |
| hook_control | node08 | True | 128 |
| unmodified | node09 | True | 128 |
| hook_control | node09 | True | 128 |

## Selected T1 probe measurements

Only complete 128-prompt Code cohorts appear. Ratios compare with the unmodified AUF parent on the same node; radial/perpendicular interventions instead use the matching hook control. Separate timing passes remain a limitation. Acceptance includes the correction/bonus token. Output agreement is checked over the entire cohort, not inferred from small checks.

| Intervention | Node | Control | Mean TPS | Summed request seconds | Acceptance | TPS × control | Latency speedup × control | Latency reduction | Exact outputs / 128 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| unmodified | node09 | unmodified | 58.5547 | 1138.60 | 2.3456 | 1.0000 | 1.0000 | 0.00% | 128 |

Latency speedup = summed control seconds / summed intervention seconds; below1 means slower. Latency reduction =100 × (1 − intervention seconds / control seconds); negative means increased latency. These are direct comparisons to the AUF parent, not percentages of native-drafter speedup retained. Matrix/activation energy alone does not establish decoding performance.

| Intervention | Node | Complete | Saved prompts |
|---|---|---|---:|
| unmodified | node09 | True | 128 |
| fusion_remove | node09 | False | 39 |
| random_remove | node09 | False | 22 |

## T1 graph-mode serving

Speedups use aggregate tokens/sec at matched concurrency. Mean per-request TPS is separate. Acceptance=1+accepted draft tokens/num_drafts. Memory is maximum of before/after snapshots, not a measured peak. Separate timing passes, one sample per cell; no confidence intervals. Any output disagreement requires review before a comparative claim.

BF16 vLLM FLASH_ATTN, upstream batch invariance, compilation disabled, full CUDA graphs. Fixed512-request mixture,128 per task; greedy,2,048-token cap. No instrumented diagnostic timings appear here.

| Method | Clients | Aggregate tok/s | × AR | × native | Mean request tok/s | Acceptance | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Exact / AR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mapped | 4 | 482.5971 | pending | pending | 144.3129 | 4.4889 | 2.810 / 14.516 | 0.119 / 0.163 | pending |
| mapped | 8 | 962.4771 | pending | pending | 144.6928 | 4.4889 | 2.758 / 14.525 | 0.118 / 0.167 | pending |

| Method | Reference concurrency | Compared concurrency | Exact outputs /512 |
|---|---:|---:|---:|
| mapped | 4 | 8 | 512 |

Cross-concurrency checks compare the same method. They do not replace the matched AR checks.


2/20 full timing cohorts complete. Matched AR comparisons available: 0/20; matched native: 0/20. Observed pairwise disagreements: 0. Missing comparisons are pending, not verified.

| Method | Clients | Node | State |
|---|---:|---|---|
| ar | 1 | node08 | pending |
| eagle3 | 1 | node09 | pending |
| mapped | 1 | node08 | pending |
| native | 1 | node09 | pending |
| ar | 4 | node09 | pending |
| eagle3 | 4 | node09 | pending |
| mapped | 4 | node08 | complete; matched-output audit below |
| native | 4 | node09 | pending |
| ar | 8 | node09 | pending |
| eagle3 | 8 | node09 | pending |
| mapped | 8 | node08 | complete; matched-output audit below |
| native | 8 | node09 | pending |
| ar | 16 | node09 | pending |
| eagle3 | 16 | node09 | pending |
| mapped | 16 | node08 | pending |
| native | 16 | node09 | pending |
| ar | 32 | node09 | pending |
| eagle3 | 32 | node09 | pending |
| mapped | 32 | node08 | pending |
| native | 32 | node09 | pending |

## Full standalone output audit

Exact native agreement supports matched-output native comparisons. AR differences are not automatically waived by small-check BF16 traces. AR timing ratios remain descriptive, not certified identical-output acceleration.

| Cohort | Task | Exact vs native /128 | Exact vs AR /128 |
|---|---|---:|---:|
| T1_mse100_n4096_e3_lr0.001_gsm_part0 | gsm | 128 | 62 |
| T1_sweep_auf_n8192_a32_e3_selected8k_hook_control_math_part0 | math | 128 | 41 |
| T1_selected_ba56_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_mse100_n4096_e3_lr0.001_math_part0 | math | 128 | 41 |
| T1_selected_ba28_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_delta128_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_perpendicular_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_unmodified_math_part0 | math | 128 | 41 |
| T1_selected_body128_decay7_n8192_e3_chat_part0 | chat | 128 | 22 |
| T1_selected_fusion_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_selected_body128_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_restore1_math_part0 | math | 128 | 41 |
| T1_mse100_n4096_e3_lr0.001_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_delta2_math_part0 | math | 128 | 41 |
| T1_selected_ba28_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_mse100_n4096_e3_lr0.001_chat_part0 | chat | 128 | 22 |
| T1_selected_ba56_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_selected_fusion_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_fusion_auf_n8192_e3_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_unmodified_code_part0 | code | 128 | 32 |
| T1_selected_fusion_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_body128_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_restore3_math_part0 | math | 128 | 41 |
| T1_selected_body128_decay7_n8192_e3_gsm_part0 | gsm | 128 | 62 |
| T1_sweep_auf_n8192_a32_e3_selected8k_random_remove_math_part0 | math | 128 | 41 |
| T1_selected_ba128_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_hook_control_math_part0 | math | 128 | 41 |
| T1_selected_ba28_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_body128_auf_n8192_e3_gsm_part0 | gsm | 128 | 62 |
| T1_sweep_auf_n8192_a32_e3_selected8k_radial_math_part0 | math | 128 | 41 |
| T1_selected_joint_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_native_gsm_part0 | gsm | 128 | 62 |
| T1_selected_ba56_auf_n8192_e3_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_unmodified_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_restore0_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_restore4_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_delta32_math_part0 | math | 128 | 41 |
| T1_selected_body128_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_joint_auf_n8192_e3_code_part0 | code | 128 | 32 |
| T1_mse100_n8192_e3_lr0.001_gsm_part0 | gsm | 128 | 62 |
| T1_selected_ba56_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_mse100_n8192_e3_lr0.001_code_part0 | code | 128 | 32 |
| T1_sweep_auf_n8192_a32_e3_selected8k_delta1_math_part0 | math | 128 | 41 |
| T1_native_code_part0 | code | 128 | 32 |
| T1_selected_body128_auf_n8192_e3_code_part0 | code | 128 | 32 |
| T1_selected_ba128_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_joint_decay7_n8192_e3_math_part0 | math | 128 | 41 |
| T1_selected_joint_auf_n8192_e3_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_fusion_remove_math_part0 | math | 128 | 41 |
| T1_selected_ba128_auf_n8192_e3_code_part0 | code | 128 | 32 |
| T1_native_chat_part0 | chat | 128 | 22 |
| T1_selected_ba128_decay7_n8192_e3_code_part0 | code | 128 | 32 |
| T1_native_math_part0 | math | 128 | 41 |
| T1_sweep_auf_n8192_a32_e3_selected8k_restore2_math_part0 | math | 128 | 41 |
| T1_mse100_n8192_e3_lr0.001_math_part0 | math | 128 | 41 |
| T1_selected_body128_auf_n8192_e3_chat_part0 | chat | 128 | 22 |
| T1_selected_ba28_auf_n8192_e3_code_part0 | code | 128 | 32 |

## Reused16k MSE50 endpoint

| Task | TPS | × native | Observed AR TPS ratio | Acceptance | Fit min |
|---|---:|---:|---:|---:|---:|
| math | 219.5402 | 0.9989 | 5.8022 | 7.9892 | 37.21 |
| gsm | 175.2307 | 0.9848 | 4.6404 | 6.2536 | 37.21 |
| code | 128.5359 | 0.8477 | 3.4279 | 4.7515 | 37.21 |
| chat | 81.0312 | 0.9053 | 2.3094 | 2.8882 | 37.21 |

Fit time is repeated for readability; all four tasks share one fitted checkpoint.

## Mechanism plot

![Measured Math intervention effects](../experiments/dflash_mse100_20260914/results/figures/math_interventions.svg)

## Scaling plots

![Recipe performance and acceptance across example counts](../experiments/dflash_mse100_20260914/results/figures/recipe_scaling.svg)

![Recipe fitting cost](../experiments/dflash_mse100_20260914/results/figures/recipe_cost.svg)

These plots compare measured4k/8k endpoints. Separate timing passes and different loss-specific learning rates preclude interpreting small TPS differences as isolated coverage effects. No confidence intervals or extrapolated scaling law are claimed.

## Provenance and limitations

Pinned model revisions, code hashes, export hashes and evaluation contracts are retained in the per-fit metadata and validation receipts. Dataset source-revision reconciliation noted in the method remains outstanding. Feature persistence, preprocessing, initializer and export costs must be added before quoting an end-to-end adaptation budget. The local report assembly manifest records every incorporated document hash.

Full acceptance histograms and survival probabilities are available in [selected_acceptance_distribution.csv](../experiments/dflash_mse100_20260914/results/selected_acceptance_distribution.csv). These standalone counters are distinct from the serving scheduler counters. Both include their documented bonus/correction convention.
