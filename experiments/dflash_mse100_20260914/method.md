# T1 pruned sweep: method and interpretation

This is the current T1 study, transferring the Qwen3-4B DFlash drafter to the frozen Qwen3-8B target. T2/T3/T4 are outside the active scope. Training and standalone evaluation use the pinned Transformers/SpecForge components; the production concurrency experiment uses vLLM and has a separate table. Results remain provisional until the outstanding full evaluations and output audits finish.

## Models and the interface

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

## Data, coverage and training loop

All T1 fits reuse the audited saved 8B-generated cohort of16,384 unique sequences. The4k/8k/16k sizes are the first4,096/8,192/16,384 entries of that fixed order, not fresh generated cohorts. Training responses have a4,096-token generation cap; sequences can end earlier. Source and target Transformers perform causal teacher-forced passes over the **same saved prompt and response token IDs**. No independent 4B response is generated.

The authoritative cohort preserves each ID, token hash, source row ID and original shard hashes. The present normalized cohort does not itself name a public dataset revision; that source-dataset attribution must be reconciled from original generation metadata before claiming a complete from-scratch public-data reproduction. Saved-token reproduction is pinned independently by the cohort and token hashes.

MSE50 keeps $\lceil n_p/2\rceil$ prompt positions and $\lceil n_r/2\rceil$ response positions, sampled separately without replacement. Seeds depend on the saved sequence's token hash and segment. Sampling is fixed across epochs. MSE100 keeps every valid prompt and response position, including the final token. Padding is excluded in both. Full hidden states are processed causally before positions are selected; sparse persistence does not mean independently encoding isolated tokens.

Token-objective training uses the cached full target context and32 sampled valid block anchors per example. Each block contains one clean anchor followed by15 masked positions. Only response labels are supervised; preceding prompt hidden states remain context. Context attention cannot see target states at or after the anchor, and separate draft blocks cannot attend to one another. Within-block draft attention is bidirectional. Labels at offset $j$ are the saved target token at the anchor plus $j$, for $j=1,\ldots,15$.

All current T1 fits use three epochs, final checkpoint, two GPUs, two examples per GPU per microbatch, and two accumulation microbatches: eight examples per optimizer update. There are1,536 updates at4k,3,072 at8k and6,144 at16k. Each epoch uses a deterministic shuffle with seed42 plus epoch index. AdamW has zero weight decay; gradient norm is clipped at1. Learning rate warms up over5% of updates and follows cosine decay. MSE uses LR$10^{-3}$; AUF and decaying CE use LR$10^{-4}$. Therefore these are **recipe comparisons**, not losses isolated at one common learning rate.

Trainable parameters and MSE reconstruction calculations are FP32; cached features and exports are BF16. Token-objective draft computation uses BF16 autocast with the frozen vocabulary head. Reported fit time excludes feature collection, model setup, interface initialization and export; those costs must remain separate from end-to-end adaptation cost.

## Exact losses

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

## Evaluation and scope of claims

Standalone evaluation uses128 fixed prompts each from MATH test, GSM8K test, pinned LiveCodeBench releases and UltraFeedback-derived single-turn instructions. These are not HumanEval or MT-Bench. Use the saved nonthinking prompt IDs, greedy decoding, natural EOS and a2,048-token response cap. No new checkpoint is selected from a development evaluation. The confirmation prompts have nevertheless been used for recipe selection in this sweep; their original name does not make the current comparison an untouched statistical confirmation.

Standalone TPS is the arithmetic mean of per-request output tokens divided by request latency. Pooled acceptance is total runtime-reported emitted tokens divided by verification steps, including correction/bonus tokens. Latency speedup is summed reference request time divided by summed candidate request time. These are different statistics. EAGLE uses its pinned Transformers tree implementation and its separately documented emitted/verification accounting.

BF16 AR and speculative execution can select different tokens around numerical ties. Individual small-check discrepancies were reproduced and traced to target argmax differences; this qualifies standalone comparisons and is not proof of universal bitwise AR equivalence. Full probe outputs are additionally compared against their matching unmodified control. No speed table should silently substitute a small check for a full-output comparison.

P5 serves the fixed512-request mixture at concurrency1/4/8/16/32 for AR, native DFlash, mapped DFlash and native vLLM EAGLE. It uses pinned BF16 vLLM FLASH_ATTN, upstream batch-invariant operations, compilation disabled and full CUDA graphs. Prefix caching is enabled and reset before measurement; warmup is excluded. This is an explicit runtime configuration, not the original compiled-mode timing setup. The actual uninstrumented server must reproduce reviewed small outputs before each full pass. Report aggregate throughput and matched-concurrency speedups separately from mean request TPS; report TTFT and latency quantiles. Memory snapshots are not a measured peak. Full-cohort agreement and absence of timed JIT are required before accepting comparative results.

## Reading the mechanisms

Geometry describes MSE50/AUF/decay8k checkpoints on64 training examples and7,090 sampled positions (2,994 prompt,4,096 response). Activation energy is uncentered and includes any constant correction. It is not variance explained after mean subtraction.

Live interventions use the AUF parent, not the selected MSE parent. Delta compression truncates each $W_i-W_{0,i}$; branch restoration replaces one trained map with its initializer. Radial/perpendicular splits are relative to the initial fused context before RMSNorm, with a matched hook control. Subspace removal eliminates either the leading32 right-singular directions of $F_i(W_i-W_{0,i})$ or32 random directions per branch. The latter is rank-matched, not energy-matched.

The selected Code confirmation compares unmodified, leading-direction removal and random removal on the same node. Its results must be measured, not inferred from Math. Negative results remain evidence: this AUF parent is slower than the native drafter, so a percentage of "native speedup retained" would be misleading. Report direct parent-relative speed, latency and acceptance instead.

The complete saved-output audit is reported separately. Completed DFlash variants so far match native DFlash on all128 prompts per cohort, but native DFlash and AR differ on a substantial subset. Small-check target-logit traces explain particular events only. Until the full AR differences are resolved, AR TPS ratios are descriptive timing measurements, not certified same-output acceleration; native-relative comparisons retain their explicit full-output agreement evidence.
