# Qwen3-8B: AUF five-W adaptation and multi-LoRA serving

Two domains: GSM8K math and CodeAlpaca coding. Every inference target is Qwen3-8B plus the corresponding published target LoRA. The native 8B DFlash drafter is frozen except for our external five-W mapper during fitting. No target LoRA is trained in this study.

## Assets, data and fitting

Target: Qwen/Qwen3-8B revision `b968826…`; native draft: z-lab/Qwen3-8B-DFlash-b16 revision `9b41424…`. Exact pinned asset records and active paths are in `experiments/dflash_ready_20260913/setup/qwen8b.json` and the download manifests. Math adapter: `sumitdotml/lora-and-friends`, revision `6c91e19043bb9c784b7f982f488a134f043dd944`, subfolder `checkpoints/best-checkpoints/attention_only/seed-0/step-3169`; rank8,alpha32,q/k/v/o. It was published as an OpenMathSFT adaptation, not a GSM8K-trained target. Saved tensors are attention-only despite broader adapter metadata. Coding uses the pinned published CodeAlpaca adapter in `model_staging/qwen3_8b_loras/codealpaca` (rank8,alpha16,q/v); full dataset/prompt records are in `setup/qwen8b_data`.

Each domain uses4,096 unique training prompts and128 held-out evaluation prompts. Apply each target's tokenizer/chat template with thinking disabled; coding system message is “You are a helpful coding assistant.” Training rollouts use the active target with native DFlash, greedy decoding, block16, cap4,096, then one teacher-forced target prefill captures all five context layers. Dense features and exact token IDs are persisted. Sampling32 anchor blocks per example is **not dense loss supervision**. No rollout regeneration occurs during mapper fitting or serving.

For five frozen fusion blocks $F_i$, context vectors $h_i\in\mathbb R^{4096}$ and identity-initialized $W_i\in\mathbb R^{4096\times4096}$,

$$z=\sum_{i=1}^{5}F_iW_i h_i,\qquad u=\operatorname{RMSNorm}(z).$$

Only W is trained:83,886,080 parameters/domain. The target and all native drafter weights remain frozen. Inference exports the folded weights $F_iW_i$, adding no new matrix multiplication to fusion. The target's untied output head is loaded separately from input embeddings.

For valid mask $m_{aj}$ and draft probabilities $q_{aj}$ at the target-generated label $y_{aj}$, AUF uses the detached preceding-correctness mask

$$s_{aj}=\operatorname{stopgrad}\prod_{k<j}\mathbf1[\arg\max_v q_{ak}(v)=y_{ak}\ \lor\ m_{ak}=0],$$
$$L=\frac{\sum_{a,j}m_{aj}s_{aj}[-\log q_{aj}(y_{aj})]}{\sum_{a,j}m_{aj}s_{aj}}.$$

The first wrong position is included; later block positions are omitted. The mask changes with the current drafter predictions. This is our AUF modification, not the upstream DFlash decaying CE. The implementation reduces valid labels within microbatches and then averages through gradient accumulation/DDP; it does not compute one global dataset ratio.

Training: one epoch,seed42,AdamW learning rate1e−4,weight decay0,clipping1,5% warmup/cosine schedule; two GPUs,2 examples/GPU,accumulation2,global batch8,512 optimizer updates. Use the final checkpoint; no evaluation-based checkpoint selection. Exact source hashes and training history are preserved in each `modules/<domain>/maps_full/summary.json`.

## Standalone results

Transformers, one L40S per evaluation, BF16 SDPA, greedy/nonthinking,128 prompts/domain,2,048-token response cap. Primary TPS is the arithmetic mean of per-request generated tokens/seconds. Model load/warmup is excluded. EAGLE uses its separate pinned upstream environment and tree configuration; its AR multiplier uses its own companion AR. Consequently the EAGLE comparison is not an identical-backend algorithm-only comparison. Output agreement and length-validity checks were waived; these timings do not prove bitwise equality.

| Domain | Method | Mean TPS | × matching AR | Gain vs native | Acceptance | Fit min | Trainable params |
|---|---|---:|---:|---:|---:|---:|---:|
| math | ar | 37.89 | 1.000 | -70.56% | 1.000 | 0.00 | 0 |
| math | native | 128.69 | 3.397 | +0.00% | 4.764 | 0.00 | 0 |
| math | mapped | 173.88 | 4.589 | +35.12% | 6.350 | 4.06 | 83,886,080 |
| math | eagle_ar | 31.19 | 1.000 | -75.77% | — | 0.00 | 0 |
| math | eagle3 | 76.25 | 2.445 | -40.75% | 3.728 | 0.00 | 0 |
| codealpaca | ar | 37.56 | 1.000 | -75.40% | 1.000 | 0.00 | 0 |
| codealpaca | native | 152.70 | 4.065 | +0.00% | 5.618 | 0.00 | 0 |
| codealpaca | mapped | 162.13 | 4.316 | +6.18% | 5.631 | 4.02 | 83,886,080 |
| codealpaca | eagle_ar | 30.32 | 1.000 | -80.15% | — | 0.00 | 0 |
| codealpaca | eagle3 | 76.21 | 2.514 | -50.09% | 4.051 | 0.00 | 0 |

## vLLM serving

One shared target and drafter on one L40S. Explicit-ID workload:256 requests (128/domain),fixed order,clients1/4/8/16/32,engine capacity32. Learned-router workload:the same two domains,12 clients/capacity12. Frozen prompt router:8,192 training prompts,255/256 held-out correct,confusion `[[128,0],[1,127]]`,3.23 CPU seconds. The router selects the target LoRA and the matching folded mapper bank. It does not mix weights token by token.

Optimized vLLM compilation mode3,CUDA graphs,supported asynchronous scheduling,BF16,batch invariance disabled. Prefix caches reset before timing; only complete rows with zero timed JIT events are reported. DFlash uses15 speculative tokens; vLLM EAGLE uses3. Timing includes loopback HTTP and request routing,excludes semaphore wait; aggregate throughput includes workload drain. Full operational metrics and exact sources are in `mixture.md` and portable `results/comparison.json`.

| Routing | Clients | Method | Mean TPS | Aggregate TPS | Gain vs native | × AR | Acceptance | Fit min (math / code) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| learned | 12 | ar | 34.20 | 394.54 | -68.33% | 1.000 | — | 0 / 0 |
| learned | 12 | eagle3 | 63.43 | 737.91 | -41.27% | 1.855 | 2.351908003890383 | 0 / 0 |
| learned | 12 | mapped | 124.28 | 1384.27 | +15.07% | 3.634 | 6.005316855870096 | 4.06 / 4.02 |
| learned | 12 | native | 108.00 | 1248.05 | +0.00% | 3.158 | 5.183989111606038 | 0 / 0 |
| oracle | 1 | ar | 39.22 | 39.69 | -75.01% | 1.000 | — | 0 / 0 |
| oracle | 1 | eagle3 | 77.87 | 80.67 | -50.39% | 1.985 | 2.3761778901401978 | 0 / 0 |
| oracle | 1 | mapped | 183.69 | 178.59 | +17.02% | 4.683 | 5.930070921985815 | 4.06 / 4.02 |
| oracle | 1 | native | 156.97 | 159.17 | +0.00% | 4.002 | 5.186187299234001 | 0 / 0 |
| oracle | 4 | ar | 35.38 | 143.12 | -72.85% | 1.000 | — | 0 / 0 |
| oracle | 4 | eagle3 | 72.74 | 299.96 | -44.18% | 2.056 | 2.352728938777848 | 0 / 0 |
| oracle | 4 | mapped | 150.72 | 593.43 | +15.66% | 4.260 | 5.896268549200403 | 4.06 / 4.02 |
| oracle | 4 | native | 130.31 | 525.87 | +0.00% | 3.683 | 5.059563448020718 | 0 / 0 |
| oracle | 8 | ar | 35.20 | 272.58 | -70.70% | 1.000 | — | 0 / 0 |
| oracle | 8 | eagle3 | 68.61 | 555.52 | -42.90% | 1.949 | 2.3642804090727303 | 0 / 0 |
| oracle | 8 | mapped | 139.09 | 1043.65 | +15.76% | 3.951 | 5.911773009599097 | 4.06 / 4.02 |
| oracle | 8 | native | 120.15 | 931.62 | +0.00% | 3.413 | 5.107587216394243 | 0 / 0 |
| oracle | 16 | ar | 33.51 | 495.40 | -65.49% | 1.000 | — | 0 / 0 |
| oracle | 16 | eagle3 | 62.56 | 945.01 | -35.58% | 1.867 | 2.3743208464398053 | 0 / 0 |
| oracle | 16 | mapped | 110.93 | 1431.21 | +14.22% | 3.310 | 5.898839841539332 | 4.06 / 4.02 |
| oracle | 16 | native | 97.12 | 1482.33 | +0.00% | 2.898 | 5.173816840811309 | 0 / 0 |
| oracle | 32 | ar | 30.59 | 512.06 | -50.64% | 1.000 | — | 0 / 0 |
| oracle | 32 | eagle3 | 55.80 | 1270.93 | -9.96% | 1.824 | 2.3705426356589148 | 0 / 0 |
| oracle | 32 | mapped | 70.05 | 1521.07 | +13.03% | 2.290 | 5.985349579344358 | 4.06 / 4.02 |
| oracle | 32 | native | 61.98 | 1569.56 | +0.00% | 2.026 | 5.1993769470404985 | 0 / 0 |

Fitting costs exclude generation/feature extraction. Raw per-example generation/capture durations and token hashes remain in the feature metadata and worker manifests; they must be included when estimating a cold-start adaptation cost. The results support a measured benefit on these two specific targets/workloads, not universal adapter performance. A100 and DGX Spark were deferred by the user. Reproduce with the qwen8b family training/export scripts and ready/portable benchmark scripts; regenerate this report with `python3 scripts/report_qwen8b.py`.
