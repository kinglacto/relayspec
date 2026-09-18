# DFlash cross-size drafter transfer

A frozen Qwen3-4B DFlash drafter can serve Qwen3-8B through a learned context interface. On 128 held-out NuminaMath problems, the 16,384-example linear context mapper achieves **6.389× speedup over AR8 and 1.027× over the native 8B drafter**. The 4,096-example version achieves 6.380× and 1.025×. All 20 mapped pipelines produce exactly the same 124,899 output tokens and finish reasons as AR8. This is an inference-efficiency result; task accuracy was not separately scored.

## Models and inference pipeline

Targets: `Qwen/Qwen3-8B` (hidden width 4,096) and `Qwen/Qwen3-4B` (2,560), both 36 layers. Source drafter: `z-lab/Qwen3-4B-DFlash-b16`; native comparator: `z-lab/Qwen3-8B-DFlash-b16`. The token-ID vocabularies match (151,936), but embedding/head widths differ. Model revisions and file hashes are pinned in [models.json](../experiments/dflash_cross_size/provenance/models.json).

The source draft checkpoint contains 537,427,200 parameters across 5 draft layers; the native 8B draft contains 1,048,626,432 across 5 layers. These counts exclude target embedding/head weights attached by the serving runtime. This compares reuse of the smaller pretrained draft with the available native draft; it does not isolate mapper benefit from draft-size or original draft-training differences.

The mapped pipeline runs **8B target → mapped context → frozen 4B drafter → native 8B verification**. The target, source drafter transformer, fusion/norm tensors, and source embedding/head are frozen unless that interface is explicitly mapped. No 4B teacher runs during mapped inference. DFlash proposes 15 tokens per block; the block size including its anchor/bonus convention is 16. Native vLLM performs verification and KV-cache management. There is no target fine-tuning or LoRA in this study.

## Dataset, rollouts and feature persistence

Use `AI-MO/NuminaMath-CoT`, revision `9d8d210c9f6a36c8f3cd84045668c9b7800ef517`, **only** `data/train-00000-of-00005.parquet`: 171,899 rows, reduced to 157,402 template groups. Normalize NFKC, lowercase and whitespace; replace numeric strings with `#`, normalize punctuation, and hash the resulting text. Keep one representative per group. This prevents exact and these template duplicates, not arbitrary semantic duplicates.

Select source-proportional quotas with deterministic SHA-256 ordering (`42:` + group ID), reject prompts over 1,024 tokens, and order the selected set by `split42:` + group ID. Split into **16,384 train / 256 dev / 4,096 evaluation-reserve problems**. Evaluate only the first 128 reserved problems; smaller training sizes use the first 1,024/4,096/8,192 members of the fixed training order. The 128 evaluation IDs and template-group IDs have zero overlap with the full training set. They are different problems from the same dataset, not a domain-shift test. Exact source counts, IDs' file hashes and filters are in [dataset.json](../experiments/dflash_cross_size/provenance/dataset.json).

Training user content is the problem followed by `\nSolve the problem and put your final answer within \boxed{}.` Evaluation uses `\nPlease reason step by step, and put your final answer within \boxed{}.` Both use the Qwen chat template with `enable_thinking=False` and a generation prompt. Ground-truth dataset solutions are not used as training responses.

Generate greedy **8B** continuations, with a response cap of 4,096 tokens, then concatenate each prompt and continuation. Generation uses BF16 vLLM, seed 42, no prefix cache, up to 128 active sequences, an 8,192-token batch budget, a 5,120-token context limit and up to 1,024 queued requests; persist 128 examples per shard. Training generation produced **19,779,373 response tokens**, mean 1,207.24/problem, with 9.30% reaching the cap. Both models then perform causal teacher-forced passes over the **same saved token sequence**, rather than independently generating different prefixes.

Capture five auxiliary states corresponding to zero-based layers **[1,9,17,25,33]**, using vLLM's internal collection points `(2,10,18,26,34)`. For the sweep, select one random token from each group of four, separately within prompt and response; include the final partial group. Seeds derive from SHA-256 of `42:<group_id>:<segment>`. Positions remain fixed across teachers and epochs. This samples both prompt and response states, not response states alone.

Persist BF16 tensors from both models, positions, prompt/full lengths, group IDs, layer IDs and rollout hashes. Training has **5,416,257 selected positions** out of 21,618,399 total tokens; dev has 90,290 positions. Paired vectors occupy 66,560 bytes/position: 2 bytes × 5 layers × (4,096 + 2,560). The full sampled train+dev cache occupies **366.62 GB (341.44 GiB)** including metadata. It is a sampled cache, not dense token storage. The 4k training rollout JSONL shards occupy 229,192,760 bytes (218.58 MiB). Node12 scratch retains the original rollouts and features for reuse; it is not a durable backup.

## Mapper architectures and loss

Write $h_i\in\mathbb R^{4096}$ for 8B features, $y_i\in\mathbb R^{2560}$ for corresponding 4B features, and $F_4\in\mathbb R^{2560\times12800}$ for the frozen DFlash fusion. Let

$$
\begin{aligned}
R(x) &= \frac{x}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}}, \\
N_4(x) &= \gamma_4\odot R(x), \\
D(a,b) &= \frac{\|a-b\|_2^2}{\|b\|_2^2+10^{-6}}.
\end{aligned}
$$

**Added context maps:** five bias-free $W_i\in\mathbb R^{2560\times4096}$, with $z_i=W_ih_i$ (linear), $W_iR(h_i)$ (pre), or $R(W_ih_i)$ (post). Predicted context is $\hat c=N_4(F_4[z_1;\ldots;z_5])$, and teacher context is $c=N_4(F_4[y_1;\ldots;y_5])$. Per-position loss:

$$
\ell_C=\frac15\sum_{i=1}^{5}D(z_i,y_i)+D(\hat c,c).
$$

**Fusion replacement:** a bias-free $A\in\mathbb R^{2560\times20480}$ replaces the fusion/interface combination. Apply linear, pre-RMS or post-RMS around $A[h_1;\ldots;h_5]$, retaining $N_4$ afterward. Its loss is **only** $D(\hat c,c)$; there is no per-layer reconstruction term. Pre-RMS here normalizes the complete concatenated vector, whereas added pre-RMS normalizes each layer separately.

All matrices use Xavier-uniform initialization, seed 42. Additional RMS operations have **no learned scale**; the original $\gamma_4$ is retained unchanged. Context maps have **52,428,800 trainable parameters** for both added and replacement forms. Linear added maps fold into $F_4\operatorname{blockdiag}(W_i)$ at export; no separate linear mapper multiplication is needed at inference. Nonlinear operations remain explicit where they cannot be folded.

**Embedding map E:** a bias-free linear $B:4096\to2560$, trained with $D(B e_8(t),e_4(t))$ on sampled token IDs, with special tokens appended once per example. Export precomputes the mapped embedding table.

**Head map H:** a bias-free linear $H:2560\to4096$, trained with

$$
\ell_H=\operatorname{KL}\!\left(\operatorname{softmax}(U_4q)\;\|\;\operatorname{softmax}(U_8Hq)\right).
$$

This is full-vocabulary KL at temperature 1, computed in FP32. Training states $q$ come from the frozen native 4B drafter: two anchors near 25% and 75% of each saved 8B response, 15 draft query states per anchor (**30/example**). During feature collection only, the recorded 8B anchor token conditions that draft block; generated text from this collection is discarded. These hooks are absent from evaluation. Export folds $U_8H$ into the head. E and H each have **10,485,760 parameters** and are fitted independently; C+E+H combines three fits (73,400,320 total trained parameters), not joint end-to-end training. C-only retains the original 4B embedding and tied head.

## Training protocol and completed ablations

The sweep trains on 4,096-token-capped rollouts, three epochs, selecting the **final checkpoint**, with no dev scoring or checkpoint selection. Use fused AdamW, LR 0.001, betas (0.9,0.999), weight decay 0, 5% linear warmup followed by cosine decay, gradient-norm clipping at 1, FP32 trainable weights and BF16 autocast. C/E batches contain 2,048 sampled positions; H uses 128 states with 32-state gradient-accumulation microbatches. Epoch seeds are `42 + epoch`; shuffle within each example and mix through a bounded buffer. The objective gives each training example equal total weight by weighting its positions by the inverse position count. Larger data sizes receive more optimizer steps at the same three epochs.

At 4,096 examples, test **2 context forms × 3 RMS orders × 2 interface sets = 12 pipelines**. At 1,024, 8,192 and 16,384 examples, test added-linear C and added-linear C+E+H, adding six pipelines: **18 total, assembled from 17 independent fits**. No E-only/H-only, MLP, low-rank or multi-seed variants are included. Epoch losses are recorded, but only final weights and the latest resume/optimizer state are retained; separate earlier-epoch weights are not retained.

## Evaluation contract and metrics

BF16 **vLLM 0.28.0+cu129**, PyTorch 2.13.0+cu129, Transformers 5.16.1, NVIDIA L40S; one GPU per pipeline, at most four assistant GPUs concurrently. One request at a time per engine. Temperature 0, top-p 1, top-k −1 (disabled), min-p 0, repetition penalty 1, presence/frequency penalties 0, seed 0, stop ID 151645, ordinary EOS, output cap **2,048**, context limit 4,096. Async scheduling and prefix caching are off; batch invariance is enabled, attention is FLASH_ATTN, compilation mode 0, FULL CUDA graphs with capture sizes [1,2,4,8,16,32,64], maximum sequences 8 and batched-token budget 2,048. Four reserved dev prompts warm each engine; this is not dev checkpoint selection.

Time each synchronous `generate` call. Setup, warmup, telemetry and correctness checks are outside request timing; retain cold compile/capture time separately and time the warmed repetition. Controls use the same prompt IDs and runtime contract, on separate allocations. All 22 rows (20 mapped pipelines plus two controls) match AR8 token-for-token and in finish reason. Each produces **124,899 tokens**, mean **975.773/problem**: 104 EOS-ended and 24 capped (**18.75%**).

Speedup = summed AR8 request time / summed pipeline request time. “vs native8” uses native request time as numerator. Tokens/s = total output tokens / summed request time; because outputs match, the throughput ratio equals the wall-time speedup. These are per-request latency measurements, not batched serving throughput. Acceptance length = **1 + total accepted draft tokens / total verification iterations**, pooled over measured requests, including vLLM's bonus-token convention. It is not acceptance probability. Raw accepted-token and iteration counts are retained in the metrics files.

The decoding settings follow the non-thinking greedy DFlash protocol, but this is not an exact paper replication: NuminaMath/128 prompts, vLLM/L40S and end-to-end request timing differ from the paper's datasets, Transformers/H200 and decode-only timer. No claim of benchmark math accuracy or a universal proof of numerical equivalence is made.

### Training-size results

| Variant | tok/s | vs AR8 | vs native8 | Acceptance | Eval request s | Fit s |
|---|---|---|---|---|---|---|
| AR8 | 26.23 | 1.000× | 0.161× | — | 4760.89 | 0.00 |
| Native 8B draft | 163.23 | 6.222× | 1.000× | 7.274 | 765.18 | 0.00 |
| C, 1,024 examples | 159.88 | 6.094× | 0.980× | 6.743 | 781.19 | 46.97 |
| C+E+H, 1,024 | 91.60 | 3.492× | 0.561× | 3.846 | 1363.53 | 70.99 |
| C, 4,096 examples | 167.38 | 6.380× | 1.025× | 7.062 | 746.18 | 237.25 |
| C+E+H, 4,096 | 114.25 | 4.355× | 0.700× | 4.814 | 1093.21 | 331.18 |
| C, 8,192 examples | 167.30 | 6.377× | 1.025× | 7.069 | 746.57 | 390.01 |
| C+E+H, 8,192 | 124.09 | 4.730× | 0.760× | 5.229 | 1006.55 | 561.08 |
| C, 16,384 examples | 167.60 | 6.389× | 1.027× | 7.078 | 745.22 | 887.55 |
| C+E+H, 16,384 | 131.23 | 5.002× | 0.804× | 5.533 | 951.76 | 1210.82 |

### Architecture results: 4,096 training examples

| Variant | tok/s | vs AR8 | vs native8 | Acceptance | Eval request s | Fit s |
|---|---|---|---|---|---|---|
| added, linear, C | 167.38 | 6.380× | 1.025× | 7.062 | 746.18 | 237.25 |
| added, linear, C+E+H | 114.25 | 4.355× | 0.700× | 4.814 | 1093.21 | 331.18 |
| added, pre, C | 164.15 | 6.257× | 1.006× | 6.940 | 760.87 | 186.51 |
| added, pre, C+E+H | 113.61 | 4.330× | 0.696× | 4.780 | 1099.39 | 280.44 |
| added, post, C | 161.68 | 6.163× | 0.990× | 6.867 | 772.53 | 171.86 |
| added, post, C+E+H | 112.25 | 4.279× | 0.688× | 4.757 | 1112.70 | 265.79 |
| replacement, linear, C | 165.68 | 6.316× | 1.015× | 7.008 | 753.84 | 154.49 |
| replacement, linear, C+E+H | 114.07 | 4.348× | 0.699× | 4.796 | 1094.93 | 248.42 |
| replacement, pre, C | 166.03 | 6.329× | 1.017× | 7.010 | 752.27 | 160.10 |
| replacement, pre, C+E+H | 113.76 | 4.336× | 0.697× | 4.794 | 1097.93 | 254.03 |
| replacement, post, C | 165.85 | 6.322× | 1.016× | 7.012 | 753.09 | 154.56 |
| replacement, post, C+E+H | 114.10 | 4.349× | 0.699× | 4.798 | 1094.68 | 248.49 |

“Fit s” sums the fitting times of the constituent modules; shared E/H fits are reused across configurations, so do not sum these per-pipeline cells as total study cost.

### Training losses and fitting cost

Epoch averages are measured during optimization, not separate final-checkpoint evaluations. C added/replacement use different objectives; E uses relative squared error and H uses KL, so losses across these groups are not directly comparable.

| Module, examples, form/order | Epoch 1 | Epoch 2 | Epoch 3 | Fit s | Steps |
|---|---|---|---|---|---|
| C, 1024, added/linear | 2.00596 | 0.55582 | 0.39716 | 46.97 | 513 |
| C, 16384, added/linear | 0.74544 | 0.33025 | 0.23950 | 887.55 | 7935 |
| C, 4096, added/linear | 1.13352 | 0.37370 | 0.26512 | 237.25 | 1980 |
| C, 4096, added/post | 4.89584 | 4.37799 | 4.33374 | 171.86 | 1980 |
| C, 4096, added/pre | 0.95668 | 0.33044 | 0.27465 | 186.51 | 1980 |
| C, 4096, replacement/linear | 0.43914 | 0.15451 | 0.14228 | 154.49 | 1980 |
| C, 4096, replacement/post | 0.43914 | 0.15450 | 0.14228 | 154.56 | 1980 |
| C, 4096, replacement/pre | 0.43915 | 0.15450 | 0.14228 | 160.10 | 1980 |
| C, 8192, added/linear | 0.90035 | 0.34458 | 0.24665 | 390.01 | 3957 |
| E, 1024, added/linear | 0.41175 | 0.08219 | 0.06009 | 4.12 | 519 |
| E, 16384, added/linear | 0.12321 | 0.04090 | 0.03228 | 38.84 | 8031 |
| E, 4096, added/linear | 0.20810 | 0.04548 | 0.03539 | 17.99 | 2004 |
| E, 8192, added/linear | 0.15729 | 0.04142 | 0.03304 | 21.37 | 4005 |
| H, 1024, added/linear | 12.30173 | 10.77130 | 7.53912 | 19.89 | 720 |
| H, 16384, added/linear | 14.87758 | 11.81963 | 6.25464 | 284.44 | 11520 |
| H, 4096, added/linear | 13.46164 | 11.48370 | 7.08629 | 75.94 | 2880 |
| H, 8192, added/linear | 14.05629 | 11.65295 | 6.71091 | 149.69 | 5760 |

### Rollout-length comparison

Two additional C-only, added-linear mappers use 16,384 examples and **32 uniformly spaced, rounded positions over the full prompt+response sequence**, with either a 512- or 4,096-token response cap. Both use 768 optimizer steps over three epochs, the same AdamW/LR/normalization objective, batch 2,048, and a 256-problem dev set. Select the lowest dev-loss checkpoint at epoch boundaries (both select the third epoch); retain best and last weights. Here batches shuffle shards and positions and average sampled positions. This is a different feature-sampling/checkpoint-selection setting from the 25% sweep; do not attribute differences between those settings solely to rollout length.

| Variant | tok/s | vs AR8 | vs native8 | Acceptance | Eval request s | Fit s |
|---|---|---|---|---|---|---|
| 512-token cap, 32 positions | 165.55 | 6.310× | 1.014× | 6.981 | 754.45 | 131.49 |
| 4,096-token cap, 32 positions | 165.49 | 6.308× | 1.014× | 6.982 | 754.70 | 131.71 |

| Training response cap | Last minibatch loss | Best dev loss | Steps | Fit s |
|---|---|---|---|---|
| 512 | 0.30378 | 0.30642 | 768 | 131.49 |
| 4096 | 0.29345 | 0.28319 | 768 | 131.71 |

The two rollout-length variants have nearly identical throughput and acceptance on this evaluation. Their last-minibatch losses are not comparable to the sweep’s epoch averages.

## Interpretation, uncertainty and cost

At 4,096 training examples, added pre-RMS is 0.981× and added post-RMS is 0.966× the plain-linear throughput. Neither improves this configuration. Replacement linear/pre/post have nearly identical performance. Mapping E/H alongside C reduces acceptance and speed at every tested size. C-only at 4k/8k/16k is essentially tied here; 1k retains 97.95% of native throughput. Lower reconstruction loss does not directly imply higher acceptance or speed, and the mapper does not receive a draft-token task loss.

The best mapper’s paired-prompt bootstrap 95% interval for speedup over native is **[1.019, 1.035]** (2,000 resamples, seed 42). Full intervals for every row appear in the metrics JSON. These reflect prompt sampling only, not training-seed, allocation or repeated-run variance. The 128 problems have been inspected repeatedly; use a fresh test set for confirmatory claims. There is no held-out reconstruction-loss curve for the fixed-final sweep, so its falling training losses do not exclude overfitting. Fewer examples also mean fewer updates, confounding data size with optimization budget.

The 17 independent sweep fits took **3001.59 summed seconds (0.834 GPU-hours of measured fitting)**, excluding allocation/startup/capture. Sampled train+dev feature capture took 3299.02 summed capture seconds plus 753.41 write/hash seconds; these stages are reusable across fits. The 20-pipeline evaluation and its validation jobs used **6.033 charged GPU-hours**, with four GPUs maximum. Controls, rollout generation and training are not included in that evaluation figure. The 4k generation workers took 100m15s and 101m36s; this is a reusable data-generation cost, not paid per mapper. Reported request-time sums are not parallel wall-clock duration. Exact stage/job accounting is in the metrics and provenance records; unrelated work is excluded.

## Standalone native 4B GSM8K measurement

A separate protocol characterizes native 4B DFlash: canonical `dflash==0.1.0` Transformers benchmark, GSM8K `main` test split, 128 prompts selected with seed 42, greedy non-thinking generation capped at **256** new tokens. AR throughput **37.92 tok/s**, DFlash **166.84 tok/s**, reported decode speedup **4.40×**, mean acceptance **6.09/16**. Acceptance distribution for lengths 0–16 (%): `[0.0,13.6,15.3,12.8,9.0,8.5,7.1,5.1,4.6,3.7,3.0,2.8,2.2,2.2,1.7,1.4,6.9]`. Job 27420, 1,005 seconds on one L40S; charged 0.283333 GPU-hours. Only upstream aggregate metrics were retained, so no exact-token or task-accuracy claim is made for this row. Its backend, dataset, cap and timer differ; do not mix it into the NuminaMath speedup denominator.

## Reproduction and artifacts

The canonical collection is [experiments/dflash_cross_size](../experiments/dflash_cross_size/README.md): selected source snapshots, configs, training summaries, a single command entry point, raw-artifact links, and source/checkpoint checksums. [metrics.csv](../experiments/dflash_cross_size/results/metrics.csv) and [metrics.json](../experiments/dflash_cross_size/results/metrics.json) include all 22 rows, accepted counts, verification counts, request times, throughput, speedups, token counts, finish rates, paired intervals, setup/warmup time, peak GPU memory, and Slurm IDs. They also include mean TTFT and a vLLM timestamp TPOT proxy, `(last_token_ts − first_token_ts)/(output_tokens − 1)`; this proxy is not the paper's timer. [training.csv](../experiments/dflash_cross_size/results/training.csv) includes all 17 fits, losses, steps, parameter/position counts and times.

Run `python3 experiments/dflash_cross_size/study.py verify` to audit the saved raw outputs and source hashes, and `python3 experiments/dflash_cross_size/study.py report` to rebuild this report without GPUs. The README gives the generation → capture → fit → export → evaluation sequence and required environment. Preserve the pinned source shard, IDs, model revisions, tokenizer/chat template, sampled positions and exported weights. Runtime artifacts remain under `/tmp/yashas.kotre/spec_decode` on node12; the master project root is control metadata only, and `/home/yashas.kotre/opsd/.venv` is read-only. Existing storage paths are retained for dependent studies; the collection's `artifacts/` links provide one entry point. No GPU experiment was launched to assemble this report.
