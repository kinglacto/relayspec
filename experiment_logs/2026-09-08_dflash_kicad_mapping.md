# KiCad-LoRA target: original versus adapted DFlash drafter

The deployment target is **Qwen3-4B with the KiCad LoRA active in every pipeline**. Only the drafter changes. No unadapted-target comparison is part of this experiment. All three speculative pipelines match the same LoRA-target AR reference on 128/128 prompts, token IDs and finish reason (384 speculative comparisons).

## Models, data and prompts

Target: Qwen/Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c` with AbijahKaj/qwen3-4b-kicad-netlist `ba1878e0777bf02c22bcef1c3e9b79095181d455`. Frozen target LoRA is r64/alpha32 on attention/MLP, 132,120,576 parameters, with no embedding/head updates. Drafter: z-lab/Qwen3-4B-DFlash-b16 `b74e3a329c4d963783143b1e970d95b002be72bd`, 537,427,200 backbone parameters. Training implementation: SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`.

Use historical AbijahKaj/kicad-netlist-sft-dataset revision `52ce8608c3c0fd2f1b6b68e93b8784b88bc92373`, whose responses are KiCad s-expressions. Follow publisher train_local.py ordering (tool rows then direct rows), original tokenizer/chat template with thinking disabled, full text encode and <=8192-token filter, then Dataset.train_test_split(test_size=.02,seed=42). This reproduces 16,738 retained rows: 16,403 train and 335 validation, with no template failures. From the direct author training rows, deduplicate system/user prompt hashes and shuffle with Python Random(42), selecting 4,096 mapper-training prompts. From author validation retain direct non-tool rows without exact training-prompt overlap, shuffle with Random(20260908), select 128. Exact mapper train/eval prompt overlap is zero. This reconstructs author validation, not an independent target-quality test; matching the filtered count cannot certify an unpublished original data pin. Source repositories can overlap across splits.

Preserve original system and user messages; append the Qwen generation prompt with enable_thinking=False. The system requests a complete KiCad s-expression export with design/components/nets, pin connections and library/footprint metadata. Exact messages and IDs are in setup/train.json and setup/eval.json. Original assistant references are not CE labels and are not passed to generation. No task-quality verifier filters examples or gates this inference comparison.

## Rollout generation and feature persistence

Generate greedy continuations from the fixed LoRA target, capped at 4,096 new tokens. Native vLLM DFlash accelerates collection using the same target verifier; its 32-example check exactly matches LoRA AR tokens and finish reasons. The first 32 checked AR rollouts/features are reused. Persist complete prompt/output token IDs, decoded text and finish reasons. Reaching the cap does not append an artificial EOS target.

Replay exactly these sequences through the same active LoRA target with vLLM pooling, saving every selected hidden vector in BF16. Five zero-based target layers [1,9,17,25,33] correspond to vLLM boundaries [2,10,18,26,34]. Each position has 12,800 feature values. Dense persistence and sampled CE anchors are separate. Validate every feature shape, finite value, row ID, sequence boundary and source-rollout hash before fitting. Features remain available for retraining.

## Parameterization and exact training objective

Concatenate $h_t\in\mathbb{R}^{12800}$ and adapt only the fusion projection:

$$
c_t=\operatorname{RMSNorm}((F_0+BA)h_t),\qquad
F_0\in\mathbb R^{2560\times12800},\ B\in\mathbb R^{2560\times56},\ A\in\mathbb R^{56\times12800}.
$$

Train 860,160 parameters, LoRA alpha 56 (scale 1), random $A$/zero $B$, no dropout or bias adaptation. Freeze $F_0$, draft body, normalization (RMSNorm epsilon1e-6), original embedding and head, and the entire target including its LoRA. The target adapter has no embedding/head deltas, so frozen shared weights are appropriate; target LoRA wrapper objects are kept separate from draft modules.

Use upstream OnlineDFlashModel with block_size16, mask token151669, eight eligible response anchors sampled uniformly without replacement per example/forward. At anchor $a$ the input is $[x_a,\mathrm{MASK}\times15]$; predict $x_{a+k}$, $k=1..15$. Draft noise positions attend bidirectionally inside their own block and only to target context strictly before $a$. No cross-block or future-target leakage. Padding, non-response and out-of-range labels are excluded. The local microbatch loss is

$$
\mathcal L_{\rm micro}(\theta)=-\frac1{|\mathcal V|}\sum_{(a,k)\in\mathcal V}\log p_\theta(x_{a+k}\mid h_{<a},[x_a,\mathrm{MASK}^{15}]).
$$

There is no MSE, KL, reward, positional weighting or loss decay (`loss_type=dflash`, `loss_decay_gamma=None`, `objective_chunk_blocks=2`). Two GPUs, microbatch 2/GPU and accumulation 2 give effective batch 8. Each update averages four locally token-normalized microbatch losses, not one globally token-weighted loss when valid counts differ.

Train three epochs/1536 updates, seed42, final checkpoint, no dev selection. Fused AdamW peak LR1e-4, betas(.9,.999), eps1e-8, weight decay0, gradient clipping 1, 5% warmup/cosine schedule. FP32 trainables with BF16 autocast. Deterministic shard/example shuffling and within-shard length bucketing; anchor seeds depend on epoch/rank/microbatch. Save resumable optimizer/parameter/stream state every 100 updates. Model/export checks cover actual gradients, frozen weights, masking, shortest/capped completions and independent FP32 merge algebra.

Compress the raw learned FP32 $\Delta F=BA$ to its leading two left singular directions $U_2$ using the eigendecomposition of $\Delta F\Delta F^\top$ with TF32 disabled:

$$
\Delta F_2=U_2(U_2^\top\Delta F),\qquad F_{\rm export}=\operatorname{BF16}(F_0+\Delta F_2).
$$

Rank2 stores 30,720 factor parameters and inherits the rank56 training cost; it is not directly trained rank2. Both evaluated learned variants use merged BF16 weights, so these measurements do not establish live adapter-switching or shared-serving memory savings.

## Evaluation and timing

All 128 fixed prompts use the active KiCad LoRA target for AR, original DFlash, trained fusion-r56 and compressed fusion-r2. vLLM0.28.0+cu129 on node06 L40S; greedy temperature0/top-p1/top-k−1/seed0, thinking disabled,8192 new-token cap and16384 context. BF16/vLLM/greedy inference differs from the publisher's NF4/Transformers/sampled setup; this is our fixed inference comparison, not an exact author task-quality reproduction.

FLASH_ATTN, compilation0, FULL_DECODE_ONLY CUDA graphs, synchronous scheduler, batch-invariant execution, max sequences16, batched-token budget8192, memory fraction.8, prefix caching off, target LoRA rank capacity64,15 speculative proposals. Four one-GPU shards per pipeline, deterministic prompt-index modulo4 assignment; each GPU times one request at a time. No cross-request batch throughput claim. Time includes prefill/decode and excludes startup, warmup, cold JIT and counter queries. Fresh matching AR/native controls define speedups; eight-prompt learned-drafter checks precede full speculative evaluation, using the same AR references.

Let $A$ be accepted draft tokens, $P$ proposed tokens and $V$ verification iterations. Report $\tau=1+A/V$, draft-only mean $A/V$, acceptance rate $A/P$, and survival $C_k/V$ where $C_k$ counts iterations accepting at least $k$ proposals. $C$ is monotone and $\sum_k C_k=A$. EOS/cap clipping can make emitted tokens per iteration differ from $\tau$. Speedups are ratios of summed prompt times. Paired prompt bootstrap uses 10,000 resamples, seed20260908; intervals describe prompt variation conditional on this timing trial, not repeated hardware trials. Token agreement is inference correctness, not circuit-design accuracy. TTFT/TPOT were not recorded.

## Results

| Drafter | Seconds | Tok/s | Acceptance length | vs original | vs AR | Training loop |
|---|---:|---:|---:|---:|---:|---|
| ar | 22344.800 | 28.67 | — | 0.1797× | 1.0000× | — |
| native | 4014.312 | 159.57 | 5.9526 | 1.0000× | 5.5663× | — |
| fusion_r56 | 3170.844 | 202.01 | 7.5048 | 1.2660× | 7.0470× | 636.9s,2 GPUs |
| fusion_svd2 | 3251.552 | 197.00 | 7.3211 | 1.2346× | 6.8720× | inherits rank56 fit |

| Drafter | 95% CI vs original | Accepted / proposed | Iterations | Cap terminations | Max observed allocated GiB |
|---|---|---:|---:|---:|---:|
| ar | [0.1747,0.1846] | —/— | — | 18 | 34.80 |
| native | [1.0000,1.0000] | 533063/1614480 | 107632 | 18 | 34.57 |
| fusion_r56 | [1.2545,1.2769] | 555343/1280610 | 85374 | 18 | 34.57 |
| fusion_svd2 | [1.2251,1.2436] | 553227/1312800 | 87520 | 18 | 34.57 |

| Drafter | $P(L\ge 1)$ | $P(L\ge 2)$ | $P(L\ge 4)$ | $P(L\ge 8)$ | $P(L\ge 15)$ |
|---|---:|---:|---:|---:|---:|
| native | 0.7277 | 0.6490 | 0.5017 | 0.2834 | 0.0626 |
| fusion_r56 | 0.6919 | 0.6167 | 0.5468 | 0.4078 | 0.2363 |
| fusion_svd2 | 0.6976 | 0.6223 | 0.5481 | 0.3957 | 0.2051 |

Training epoch losses: epoch1: 1.120306, epoch2: 0.925039, epoch3: 0.901093.

Collection: 4096 examples, 13,708,854 response tokens, 2200 cap endings, 382.246GB dense features. Rank2 retains 98.4613% of raw update energy; this is not a speedup guarantee. Training peak allocated memory on rank0: 3.45GiB.

Total study allocation including validation, collection, capture, training and evaluation: 13.1144 GPU-hours; conservative ledger charge 13.4667 GPU-hours. Remaining approved budget: 225.133 GPU-hours. Fitting-loop time excludes collection/capture/model startup. Full per-job costs and all measured counters are in results/final.json.

Overall allocation timeline span: 3.900 hours, including gaps between recorded GPU jobs.

| Phase | Allocated GPU-hours | Phase wall span (min) | Longest job seconds | Slurm jobs |
|---|---:|---:|---:|---|
| validation | 0.4108 | 174.95 | 319 | 29426, 29427, 29424, 29434, 29436, 29439, 29440, 29504, 29505, 29506 |
| generation | 1.9925 | 30.37 | 1822 | 29443, 29444, 29445, 29446 |
| feature capture | 0.6333 | 9.73 | 584 | 29468, 29469, 29470, 29471 |
| fit and cache validation | 0.5017 | 15.05 | 903 | 29473 |
| compression | 0.0064 | 0.38 | 23 | 29477 |
| eval ar | 6.4336 | 102.70 | 6156 | 29479, 29482, 29480, 29481 |
| eval native | 1.2044 | 19.35 | 1161 | 29509, 29510, 29511, 29512 |
| eval fusion_r56 | 0.9517 | 18.30 | 904 | 29514, 29515, 29516, 29517 |
| eval fusion_svd2 | 0.9800 | 21.45 | 940 | 29521, 29522, 29523, 29524 |

Phase wall span runs from its first job start to its last job end and includes gaps; overlapping phases must not be added. Validation contains sequential stages. Preparation-cost amortization below conservatively includes generation/capture/fit/compression and validation job allocations, including the reused first shard; it excludes the 128-prompt benchmark allocations.

fusion_r56: saving 6.5896 GPU-seconds/request at this single-request setting; preparation cost breaks even after approximately 1,937 matching requests.

fusion_svd2: saving 5.9591 GPU-seconds/request at this single-request setting; preparation cost breaks even after approximately 2,141 matching requests.

Interpretation: this comparison isolates drafter adaptation while holding the deployment target and its LoRA fixed. Higher mean acceptance therefore measures longer accepted blocks from that same target, without changing its emitted tokens. First-proposal survival decreases (0.7277 to 0.6919 for rank56), while all-15 survival increases (0.0626 to 0.2363): the benefit comes from the acceptance-length distribution, not uniformly better acceptance at every position. It does not establish a target task-quality gain, multi-tenant throughput, or generalization to every adapter. Compression retains weight-update energy; decoding measurements, rather than that energy alone, establish its practical effect.

Artifacts: `/tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mapping_20260908` on node06. Local source/recipes under the same family name: runtime_r2.py/generate_spec.py/capture.py, model.py/train.py/compress.py, evaluate_r2.py, pipeline_r2.py and report.py. Exact inputs in setup/, immutable job scripts and IDs in setup/jobs.json, training resumable/final checkpoints in modules/, exports in exports/, persistent rollouts/features in their named directories, raw per-shard measurements in measurements/, complete merged rows/metrics in results/. Validation JSON is kept outside experiment_logs. Dense features, rollouts and merged exports remain node-local scratch. Learned rank56 factors and rank2 factors, all source and compact results are also stored locally.
