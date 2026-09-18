# Shared fusion-expert deployment across target LoRAs

The frozen-expert router does not improve deployment speed over direct target-ID selection: its combined-traffic ratios are 0.9806× (two targets) and 0.9831× (three). Scratch expert+router training reaches 1.0088× and 1.0157× direct selection. These are modest gains driven by KiCad; math is slower than direct selection, and Rust remains essentially at native-drafter speed. This does not establish a general advantage for learned MoE routing.

All 2,560 measured speculative requests match their same-LoRA AR token IDs and finish reasons exactly. The recorded allocation span is 3 h 26 m 28 s, total 12.3417 actual GPU-hours, peak 4 GPUs. All jobs are complete and learned artifacts are backed up locally with SHA256 verification.

Every request deploys Qwen3-4B with its specified GSM8K, KiCad or Rust target LoRA. The target and its LoRA stay frozen. The experiment compares one shared DFlash drafter with different fusion-expert policies; it does not switch the deployed target based on a learned prediction.

## Models, data and routing

Target Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; original drafter z-lab/Qwen3-4B-DFlash-b16 revision `b74e3a329c4d963783143b1e970d95b002be72bd`. Target adapters: witcheer/qwen3-4b-gsm8k-grpo `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`; AbijahKaj/qwen3-4b-kicad-netlist `ba1878e0777bf02c22bcef1c3e9b79095181d455`; sylvester-francis/rust-mentor-4b `2e85d6d01827be0bdf44e86956807c9c8818b2b6`. All are applied to BF16 original Qwen3-4B; this differs from quantized author setups where applicable. None changes embedding/head weights.

Reuse 4,096 saved adapted-target training trajectories per domain, response cap 4,096, and dense BF16 context at layers [1,9,17,25,33]. No new rollout generation or feature collection. GSM8K data pin `740312add88f781978c0658806c59bc2815b9866`; KiCad data pin `52ce8608c3c0fd2f1b6b68e93b8784b88bc92373`; Strandset-Rust-v1 pin`0a8d223302712a2b34a6ad4ce1fd679031894b3d`. Preserve exact previously selected messages, splits, prompt contracts and caps from the [math](2026-09-07_dflash_lora_objective.md), [KiCad](2026-09-08_dflash_kicad_mapping.md) and [Rust](2026-09-09_dflash_coding_lora.md) reports. In particular, KiCad uses reconstructed publisher validation, and Rust uses the declared author-formatter schema bridge. Math training uses the objective-family cache; its fixed evaluation messages are `dflash_workload_transfer_20260908/setup/math_eval.json`, as in the workload-transfer comparison. KiCad and Rust evaluation messages are their respective family `setup/eval.json` files. `setup/evaluation_contract.json` records these exact sources. These are inference comparisons, not new task-quality measurements.

Use two expert sets: math+KiCad (8,192 training examples) and math+KiCad+Rust (12,288). Select residual fusion-r56 because it already has compatible fitted experts and useful results across all three domains; no drafter-body LoRA is trained here. Let h concatenate the five 2,560-dimensional features. With frozen native fusion $F_0$ and normalization $N_0$:

$$
c=N_0\!\left(F_0h+\sum_{e=1}^{E}p_e(h,d)B_eA_eh\right),\quad p(h,d)=\operatorname{softmax}(G\,\operatorname{RMS}(h)+b_d).
$$

$F_0$ is 2560×12800; each A is 56×12800 and B is 2560×56. Alpha=rank=56, so alpha/r=1; dropout 0. Router RMS has no learned gain and epsilon 1e-6; G is E×12800 and b is E×E. Each request supplies known target-ID d. Router initialization is fresh in both fits: $G=0$, $b[d,d]=+2$ and all off-diagonal entries−2. Thus the initial router favors the corresponding expert; it is not initialized with learned routing weights.

This is a dense softmax mixture: all E=2 or3 experts run at each context position. It adapts the top-k=E special case of MixLoRA softmax/top-k/renormalization (upstream`d59d09b647a9b07b0808cb0b669306c9c9215b29`) to the DFlash conditioning projection, adds a target-ID bias and normalized router inputs, and omits attention adapters and load-balancing loss. It is not official MixLoRA and makes no sparse-compute claim.

| Policy | Experts | Trainable quantities | Deployment |
|---|---|---|---|
| Native | None | None | Original frozen fusion |
| Select | Existing independently fitted r56 | None in this study | Select known target-ID expert, form $F_0$+BA in preallocated FP32 workspace and copy to fixed-address BF16 fusion on each switch |
| Router-only | Same fitted r56 experts, frozen | G,b only | Live context-dependent mixture |
| Scratch | Fresh Kaiming-uniform A and zero B for every expert | All A,B,G,b | Live context-dependent mixture |

The scratch condition does not warm-start experts. Original fusion, draft body, embedding, vocabulary head and normalization remain frozen in both training conditions. Fitted expert source paths/hashes are in setup/bank_provenance.json. Router-only inherits the cost of those earlier expert fits; this is reported separately. Scratch also changes expert initialization and joint optimizer history relative to the independently fitted bank. Consequently, a small scratch advantage alone does not isolate a benefit from learned routing; that would require a matched fresh hard-route training control. Comparing two and three experts additionally changes the training corpus and total optimizer steps.

## Exact loss and fitting recipe

Use unchanged pinned SpecForge OnlineDFlashModel `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, block 16, mask 151669, up to 8 response anchors sampled without replacement. A block contains clean $x_a$ and 15 masks, predicts $x_{a+k}$ for k=1…15, attends only to context strictly before a and bidirectionally within its own block. Clean anchors, padding and invalid labels are excluded; no cross-block attention. Labels are saved adapted-target continuations, not dataset reference answers.

$$
L_{\mathrm{micro}}=-\frac{\sum_{i,a,k}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\qquad L_{\mathrm{step}}=\tfrac14\sum_{g=1}^{2}\sum_{b=1}^{2}L_{g,b}.
$$

No MSE, KL, position decay, router reward or balance auxiliary loss. Full-vocabulary CE is processed in two-block chunks. Dense feature storage does not imply dense loss supervision. Three epochs, final checkpoint, no dev selection. Two GPUs, microbatch 2/GPU, accumulation 2, effective batch 8; fused AdamW peak LR 1e-4, betas (.9,.999), epsilon 1e-8, weight decay 0, 5% warmup/cosine, clip 1, seed 42. FP32 trainables, BF16 autocast. Interleave shuffled domain shards, bucket each shard by sequence length, partition microbatches across both ranks; each rank covers half of every domain, without resampling. Pair/triple fits have 3,072/4,608 optimizer updates. Save parameters/optimizer/stream state every 100 steps.

| Set | Fit | Trainable params | Steps | Fit seconds | Fit GPU-h | Epoch mean CE |
|---|---|---:|---:|---:|---:|---|
| pair | router | 25,604 | 3072 | 801.6 | 0.4453 | 1.32490 → 1.33357 → 1.32453 |
| pair | scratch | 1,745,924 | 3072 | 802.0 | 0.4455 | 1.53988 → 1.33379 → 1.29622 |
| triple | router | 38,409 | 4608 | 1032.0 | 0.5733 | 2.35337 → 2.34542 → 2.35156 |
| triple | scratch | 2,618,889 | 4608 | 1034.3 | 0.5746 | 2.50731 → 2.33461 → 2.31474 |

Existing expert fits cost math 179.8 s, KiCad 636.9 s and Rust 229.5 s, each on 2 GPUs. Router-only/Select inherit 0.4537 GPU-h (pair) or 0.5812 GPU-h (triple) of expert fitting, excluding their earlier generation/capture. Scratch does not inherit expert fitting. All methods reuse the same cached target data.

## Measurement contract and results

Native vLLM 0.28.0+cu129, node06 NVIDIA L40S, BF16, greedy temperature 0 / top-p 1 / top-k −1 / seed 0, thinking disabled. Fifteen speculative proposals, 16,384 context, FLASH_ATTN, batch-invariant synchronous scheduling, compilation 0, FULL CUDA-graph request configuration, prefix caching off, max sequences 16 / batched tokens 8,192 / memory fraction 0.8. Assistant training and timed evaluation phases do not overlap. One base target, resident 2/3 target LoRAs (rank capacity 64), and one drafter per engine. Dynamic routing reads a GPU selector in place so captured graphs see domain changes. Live factors are BF16 with FP32 router/weighted accumulation; the frozen base projection remains BF16.

Evaluate 128 fixed prompts/domain, response cap 2,048 for math/Rust and 8,192 for KiCad. Four independent one-GPU shards partition prompt index modulo 4. Alternate targets on each engine with one outstanding request; this is not concurrent heterogeneous batching or a saturated-server throughput benchmark. Timing includes host routing RPC, expert selection/update and target prefill/decode. Exclude model setup/warmup, counter queries and separately retained cold-JIT retries. Every output token ID and finish reason must equal its same-LoRA AR reference. Repeated forward/reverse switching is also checked.

Fresh matched shared-engine Native and Select controls define the primary speedups. Full AR timings are inherited from prior single-target measurements: AR multipliers below are explicitly historical-reference ratios, not fresh shared-engine AR deployment claims. A bounded fresh shared-engine AR check establishes output identity, not equality of those timing contracts.

$$
\tau=1+A/V,\quad\tau_{\mathrm{draft}}=A/V,\quad\mathrm{acceptance}=A/P,\quad S_{native}=T_{native}/T,\quad S_{select}=T_{select}/T.
$$

A/P/V are accepted tokens/proposed tokens/verification iterations. Tau includes the bonus token; terminal clipping can make tokens emitted per step differ. Per-position survival $C_k/V$ is retained for all 15 positions and sums to $A/V$. Bootstrap 10,000 paired prompt-cycle resamples, seed 20260909, preserves equal-domain request counts. Equal counts do not imply equal tokens or GPU time: KiCad dominates the aggregate because its outputs are longer. Intervals measure prompt variation in one timing trial, not hardware repeat uncertainty. TTFT/TPOT and functional task accuracy are not measured.

| Set | Policy | Domain/traffic | Tok/s | Tau | vs Native | vs Select | vs inherited AR | Exact |
|---|---|---|---:|---:|---:|---:|---:|---:|
| pair | native | traffic | 157.14 | 5.8963 | 1.0000× | 0.7919× | 5.4687× | 256/256 |
| pair | native | math | 119.85 | 4.4771 | 1.0000× | 0.8310× | 3.8400× | 128/128 |
| pair | native | kicad | 158.61 | 5.9526 | 1.0000× | 0.7904× | 5.5328× | 128/128 |
| pair | select | traffic | 198.42 | 7.4247 | 1.2627× | 1.0000× | 6.9053× | 256/256 |
| pair | select | math | 144.23 | 5.4650 | 1.2034× | 1.0000× | 4.6211× | 128/128 |
| pair | select | kicad | 200.66 | 7.5048 | 1.2652× | 1.0000× | 7.0000× | 128/128 |
| pair | router | traffic | 194.56 | 7.4190 | 1.2382× | 0.9806× | 6.7712× | 256/256 |
| pair | router | math | 141.55 | 5.4517 | 1.1811× | 0.9814× | 4.5353× | 128/128 |
| pair | router | kicad | 196.76 | 7.4996 | 1.2405× | 0.9805× | 6.8637× | 128/128 |
| pair | scratch | traffic | 200.16 | 7.6272 | 1.2738× | 1.0088× | 6.9660× | 256/256 |
| pair | scratch | math | 142.35 | 5.4849 | 1.1878× | 0.9870× | 4.5610× | 128/128 |
| pair | scratch | kicad | 202.61 | 7.7170 | 1.2774× | 1.0097× | 7.0679× | 128/128 |
| triple | native | traffic | 141.65 | 5.2699 | 1.0000× | 0.8256× | 4.8838× | 384/384 |
| triple | native | math | 120.02 | 4.4771 | 1.0000× | 0.8328× | 3.8455× | 128/128 |
| triple | native | kicad | 158.54 | 5.9526 | 1.0000× | 0.7904× | 5.5306× | 128/128 |
| triple | native | rust | 70.33 | 2.5150 | 1.0000× | 0.9810× | 2.1898× | 128/128 |
| triple | select | traffic | 171.57 | 6.3604 | 1.2112× | 1.0000× | 5.9154× | 384/384 |
| triple | select | math | 144.12 | 5.4650 | 1.2007× | 1.0000× | 4.6174× | 128/128 |
| triple | select | kicad | 200.59 | 7.5048 | 1.2653× | 1.0000× | 6.9975× | 128/128 |
| triple | select | rust | 71.69 | 2.5669 | 1.0193× | 1.0000× | 2.2322× | 128/128 |
| triple | router | traffic | 168.67 | 6.3604 | 1.1907× | 0.9831× | 5.8153× | 384/384 |
| triple | router | math | 142.02 | 5.4660 | 1.1833× | 0.9855× | 4.5503× | 128/128 |
| triple | router | kicad | 197.18 | 7.5025 | 1.2437× | 0.9830× | 6.8785× | 128/128 |
| triple | router | rust | 70.47 | 2.5694 | 1.0020× | 0.9830× | 2.1943× | 128/128 |
| triple | scratch | traffic | 174.26 | 6.5752 | 1.2302× | 1.0157× | 6.0080× | 384/384 |
| triple | scratch | math | 142.34 | 5.4869 | 1.1859× | 0.9877× | 4.5606× | 128/128 |
| triple | scratch | kicad | 205.82 | 7.8390 | 1.2982× | 1.0261× | 7.1799× | 128/128 |
| triple | scratch | rust | 70.54 | 2.5734 | 1.0031× | 0.9841× | 2.1966× | 128/128 |

| Set/policy | Traffic95% CI vs Native | vs Select | Routing mean/p95 ms | Routing time fraction |
|---|---|---|---:|---:|
| pair/native | [1.0000, 1.0000] | [0.7854, 0.7989] | 0.750/1.372 | 0.0046% |
| pair/select | [1.2518, 1.2733] | [1.0000, 1.0000] | 2.090/2.662 | 0.0161% |
| pair/router | [1.2275, 1.2485] | [0.9796, 0.9815] | 1.023/1.615 | 0.0077% |
| pair/scratch | [1.2622, 1.2849] | [1.0068, 1.0108] | 1.004/1.625 | 0.0078% |
| triple/native | [1.0000, 1.0000] | [0.8182, 0.8333] | 0.725/1.270 | 0.0055% |
| triple/select | [1.2001, 1.2222] | [1.0000, 1.0000] | 2.178/2.714 | 0.0198% |
| triple/router | [1.1797, 1.2016] | [0.9824, 0.9838] | 1.047/1.675 | 0.0094% |
| triple/scratch | [1.2172, 1.2431] | [1.0133, 1.0180] | 1.102/1.697 | 0.0102% |

## Routing and execution cost

| Set/fit | Context domain | Mean expert probabilities (math, KiCad[, Rust]) | Mean entropy |
|---|---|---|---:|
| pair/router | math | 0.9978, 0.0022 | 0.0139 |
| pair/router | kicad | 0.0300, 0.9700 | 0.0654 |
| pair/scratch | math | 0.9990, 0.0010 | 0.0064 |
| pair/scratch | kicad | 0.0569, 0.9431 | 0.0415 |
| triple/router | math | 0.9980, 0.0012, 0.0008 | 0.0139 |
| triple/router | kicad | 0.0095, 0.9818, 0.0087 | 0.0540 |
| triple/router | rust | 0.0075, 0.0088, 0.9836 | 0.0699 |
| triple/scratch | math | 0.9973, 0.0013, 0.0014 | 0.0169 |
| triple/scratch | kicad | 0.0115, 0.9607, 0.0277 | 0.0255 |
| triple/scratch | rust | 0.0079, 0.0102, 0.9819 | 0.0655 |

Routing diagnostics use fixed training-context samples (first row in four sorted feature shards, up to 128 uniformly spaced positions each); they do not select checkpoints and are not held-out routing-quality scores.

Total new recorded allocation: **12.3417 actual GPU-hours**, 12.8333 rounded charge. Includes bounded validation, fitting, startup and evaluation; excludes inherited data generation/capture and expert fitting. Maximum assistant GPU reservation is 4. Summed per-request times and summed fit times are not multiworker wall time.

Complete counts, acceptance rates, draft-only lengths, survival curves, caps, timing intervals, routing times, module-reachable CUDA storage/allocator snapshots and setup/cold times are in [summary JSON](../experiments/dflash_moe_deployment_20260909/results/summary.json), [metrics CSV](../experiments/dflash_moe_deployment_20260909/results/metrics.csv) and [survival CSV](../experiments/dflash_moe_deployment_20260909/results/acceptance_survival.csv). Source, immutable recipes, exact messages/references and operational validation are in [the executable family](../experiments/dflash_moe_deployment_20260909/README.md). The module-reachable storage counter can include KV tensors held inside attention modules; it is not a weights-only footprint and must not be interpreted as measured expert-memory savings. Raw outputs and learned checkpoints are preserved.
