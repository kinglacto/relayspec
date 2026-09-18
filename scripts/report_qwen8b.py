"""Final reproducible two-domain 8B study, using frozen fitted mapper banks."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1];r=root/'experiments/dflash_qwen8b_20260913'
rows=json.loads((r/'results/standalone.json').read_text());serving=json.loads((root/'experiments/dflash_portable_deployment_20260913/results/comparison.json').read_text());serving=[x for x in serving if x['size']=='qwen8b' and x['device']=='NVIDIA L40S']
s=r'''# Qwen3-8B: AUF five-W adaptation and multi-LoRA serving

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
'''
for x in rows:
 a='—' if x['acceptance'] is None else f"{x['acceptance']:.3f}"
 s+=f"| {x['domain']} | {x['method']} | {x['mean_rollout_tps']:.2f} | {x['speedup_vs_ar']:.3f} | {100*(x['speedup_vs_native']-1):+.2f}% | {a} | {x['mapper_training_seconds']/60:.2f} | {x['trainable_parameters']:,} |\n"
s+='''\n## vLLM serving\n\nOne shared target and drafter on one L40S. Explicit-ID workload:256 requests (128/domain),fixed order,clients1/4/8/16/32,engine capacity32. Learned-router workload:the same two domains,12 clients/capacity12. Frozen prompt router:8,192 training prompts,255/256 held-out correct,confusion `[[128,0],[1,127]]`,3.23 CPU seconds. The router selects the target LoRA and the matching folded mapper bank. It does not mix weights token by token.\n\nOptimized vLLM compilation mode3,CUDA graphs,supported asynchronous scheduling,BF16,batch invariance disabled. Prefix caches reset before timing; only complete rows with zero timed JIT events are reported. DFlash uses15 speculative tokens; vLLM EAGLE uses3. Timing includes loopback HTTP and request routing,excludes semaphore wait; aggregate throughput includes workload drain. Full operational metrics and exact sources are in `mixture.md` and portable `results/comparison.json`.\n\n| Routing | Clients | Method | Mean TPS | Aggregate TPS | Gain vs native | × AR | Acceptance | Fit min (math / code) |\n|---|---:|---|---:|---:|---:|---:|---:|---|\n'''
for x in sorted(serving,key=lambda x:(x['policy'],x['concurrency'],x['method'])):
 g=x.get('gain_pct_vs_native');a=x.get('gain_pct_vs_ar');ac=x.get('acceptance')
 s+=f"| {x['policy']} | {x['concurrency']} | {x['method']} | {x['mean_request_tps']:.2f} | {x['aggregate_serving_tps']:.2f} | {g:+.2f}% | {1+a/100:.3f} | {ac if ac is not None else '—'} | {'4.06 / 4.02' if x['method']=='mapped' else '0 / 0'} |\n"
s+='\nFitting costs exclude generation/feature extraction. Raw per-example generation/capture durations and token hashes remain in the feature metadata and worker manifests; they must be included when estimating a cold-start adaptation cost. The results support a measured benefit on these two specific targets/workloads, not universal adapter performance. A100 and DGX Spark were deferred by the user. Reproduce with the qwen8b family training/export scripts and ready/portable benchmark scripts; regenerate this report with `python3 scripts/report_qwen8b.py`.\n'
(root/'experiment_logs/2026-09-13_dflash_qwen8b.md').write_text(s)
print(len(rows),'standalone;',len(serving),'serving rows')
