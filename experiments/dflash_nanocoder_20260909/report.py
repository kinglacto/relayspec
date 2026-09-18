"""Render the completed standalone experiment from validated aggregate artifacts."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent
s=json.loads((R/'results/summary.json').read_text()); g=json.loads((R/'results/deployment_gate.json').read_text())
a=json.loads((R/'results/resource_audit.json').read_text()); t=s['training']; d=s['results']
rows=[]
for key,label in [('ar','Adapted target AR'),('native','Adapted target + native DFlash'),('fusion_r56','Adapted target + fusion-r56 DFlash')]:
 x=d[key];tau=x['acceptance_length_including_bonus'];rate=x['acceptance_rate']
 rows.append(f"| {label} | {x['seconds']:.2f} | {x['tokens_per_second']:.2f} | {x['speedup_vs_ar']:.4f}× | {x['speedup_vs_native']:.4f}× | {tau:.4f} | {100*rate:.2f}% |" if tau is not None else f"| {label} | {x['seconds']:.2f} | {x['tokens_per_second']:.2f} | 1.0000× | — | — | — |")
ci=d['fusion_r56']['paired_prompt_bootstrap_95']['native']
text=r'''# NanoCoder: fusion-only adaptation

The deployed target in every condition is **Qwen3-4B + usernamebetter/nanocoder-v1**. This study fits one fusion-LoRA checkpoint and compares it with the unchanged native DFlash under identical target, prompts and decoding. No drafter-body update, architecture search, learned router or MoE fit is included.

## Models, data and prompts

- Base Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; native z-lab/Qwen3-4B-DFlash-b16 revision `b74e3a329c4d963783143b1e970d95b002be72bd`.
- NanoCoder revision `f078bfc2722bdb7bf644906cc7d81662ab3de9d2`: standard rank32/alpha32 target LoRA on q/k/v/o and gate/up/down projections, no bias or saved extra modules. The target adapter is frozen throughout.
- Runtime uses the BF16 base plus the adapter. The publisher trained with an Unsloth 4-bit base; this is a documented numerical difference, not a claim of reproducing its original quantized outputs or task-quality scores.
- Dataset `HuggingFaceH4/CodeAlpaca_20K`, revision `798c567f69c8f4b12fc191015e59ee34e9afe00d`, one of the publisher-listed training sources. Use released prompts verbatim, following its instruction-strip + newline + input-strip preprocessing and published 90/10 split (seed42).
- Select 4,096 source-train prompts and 128 source-test prompts with shuffle seed20260909. Deduplicate prompt hashes within splits and exclude test prompts appearing anywhere in source train. Prompts exceeding3,072 tokens are excluded rather than truncated. Shortest/longest selected training prompts are placed first for bounded validation. Exact IDs and prompts are in `setup/train.json` and `setup/eval.json`.
- System: `You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.` Use the adapter's released chat template with `enable_thinking=False`, including the template's closed empty thinking block. Training continuation cap4,096; evaluation cap2,048. Greedy temperature0, top_p1, top_k−1, seed0.

The publisher's exact private mixture is unavailable, so the test is held out from **our fusion training**, not demonstrably from target training. Source reference completions are retained for provenance but are neither training labels nor correctness labels. This study measures drafting fidelity and latency, not coding accuracy or improvement over base Qwen.

## Training and inference

Generate the target's own greedy continuations with vLLM, four independent one-GPU workers using continuous batching, up to32 active sequences/worker. Persist all prompt/output token IDs and finish reasons. Replay those sequences through the same adapted target and persist dense BF16 features at every prompt/response position after zero-based layers [1,9,17,25,33]. No base-only teacher is used. Feature shards include source-token hashes and remain available for reuse on node06.

For concatenated target features $h_t\in\mathbb R^{12800}$, use the frozen native fusion $F_0\in\mathbb R^{2560\times12800}$ and native normalization $N_0$:

$$c_t=N_0[(F_0+\tfrac\alpha r BA)h_t],\qquad
A\in\mathbb R^{56\times12800},\quad B\in\mathbb R^{2560\times56},\quad r=\alpha=56.$$

Only A and B are trained: **860,160 parameters**. A has PEFT's random initialization and B starts at zero. The target, native draft transformer, fusion base, normalization, embedding and output head remain frozen. This is an additive learned rank56 update, not the leading56 singular directions of a fitted dense matrix. Export folds BA into F0 and casts the resulting fusion matrix to BF16; standalone inference adds no extra layer.

Training uses unchanged SpecForge DFlash source revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. Sample up to8 random distinct response anchors/example, requiring the anchor and first future label to be supervised. Each length16 block has one clean anchor and15 mask tokens (ID151669). Blocks attend strictly prior target context and bidirectionally within their own block. For anchor a, position k predicts actual generated token $x_{a+k}$. The clean anchor, padding and out-of-range labels receive zero loss weight:

$$L_{\mathrm{micro}}=-\frac{\sum_{i,a}\sum_{k=1}^{15}m_{iak}\log q_{A,B}(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\qquad
L_{\mathrm{step}}=\tfrac14\sum_{g=1}^{2}\sum_{b=1}^{2}L_{\mathrm{micro},g,b}.$$

This is hard-token CE with no hidden MSE, teacher-logit KL or position decay. Two-GPU DDP; microbatch2/GPU; two accumulation steps, globalbatch8; three epochs/1,536 optimizer updates; seed42; FP32 trainable factors and BF16 forward. AdamW LR1e−4, betas(.9,.999), eps1e−8, weight decay0, gradient clipping1; 5% linear warmup followed by cosine decay. Shards are shuffled per epoch and microbatches bucketed by sequence length. Anchor RNG is determined by seed/epoch/rank/microbatch. Use the final checkpoint, with no dev selection. Dense persistence does not mean every token is scored each update: the objective samples block anchors.

## Benchmark and results

Use vLLM0.28.0 on node06 NVIDIA L40S, BF16, batch-invariant execution, FLASH_ATTN, synchronous scheduling, prefix caching disabled, context limit8,192 and15 speculative proposals. Each standalone request is measured at concurrency1 on one GPU; conditions are independent GPU workers. AR is partitioned into two64-request workers to shorten wall time. Timing sums per-request prefill+decode, excluding model initialization/warmup and cold compilation. These are request-latency speedups, not batched-server throughput. Runtime integration retains the project's verified target-only LoRA and draft-sharing implementation; it is not an unchanged official DFlash benchmark.

Let $T_v=\sum_i t_{vi}$ and $N=\sum_i|y_i|$. Report throughput $N/T_v$, speedup $T_{AR}/T_v$ and $T_{native}/T_v$. With A accepted draft tokens, V verifier iterations and P proposals, $\tau=1+A/V$ includes the verifier token, draft-only mean is A/V, and proposal acceptance is A/P.

| Pipeline | Sum request seconds | Tokens/s | vs AR | vs native | Mean length τ | Proposal acceptance |
|---|---:|---:|---:|---:|---:|---:|
'''
text+='\n'.join(rows)+'\n\n'
text+=f"All **256 speculative requests** match their AR reference token IDs and finish reasons exactly. Each condition emits {d['ar']['tokens']:,} tokens; {d['ar']['cap_count']}/128 requests reach the2,048-token cap. Fusion/native paired-prompt bootstrap95% interval: **[{ci[0]:.4f}, {ci[1]:.4f}]×** (10,000 resamples, seed20260909). This measures prompt uncertainty for one timing trial, not repeated-run hardware variation.\n\n"
text+=f"Fit time: **{t['training_seconds']:.2f}s** on2GPUs (**{t['training_gpu_hours']:.4f}GPU-hours**), {t['optimizer_steps']} updates. Epoch mean microbatch CE: "+' → '.join(f"{x['mean_batch_loss']:.4f}" for x in t['history'])+'. These are training statistics, not held-out CE.\n\n'
text+=f"Total standalone allocation including collection, feature capture, bounded validation and benchmarks: **{a['actual_gpu_hours']:.4f}GPU-hours**, peak{a['peak_active_gpus']}GPUs, allocation span{a['allocation_span_seconds']/60:.2f}minutes. Exact per-stage records are in `results/resource_audit.json`.\n\n"
cache=json.loads((R/'validation/collection_full.json').read_text())
text+=f"Persisted training collection: **{cache['response_tokens']:,} response tokens**, {cache['cap_terminations']} capped continuations, **{cache['bytes']/1e9:.2f}GB** dense feature shards. All4,096 generated texts were checked for thinking tags; none contained them.\n\n"
text+='## Prespecified deployment decision\n\n'
text+=(f"Standalone improvement is **{d['fusion_r56']['speedup_vs_native']:.4f}×**. It exceeds the strict1.10× threshold; the separately reported conditional GSM8K/KiCad/NanoCoder12-client deployment is authorized.\n" if g['deployment_authorized'] else f"Standalone improvement is **{d['fusion_r56']['speedup_vs_native']:.4f}×**, which does not exceed1.10×. **Stop here: no mixture benchmark or further fit was launched.**\n")
text+='''
## Reproduction artifacts

Source family: `experiments/dflash_nanocoder_20260909`; canonical links: `experiments/dflash_lora/src/nanocoder`. `prepare_data.py`, `generate.py`, `capture.py`, `model.py`, `train.py`, `runtime.py` and `evaluate_variants.py` specify the full recipe; `pipeline.py` orchestrates the finite stages. Model/data manifests and contracts are in `setup/`; audited masks, causality, gradients, export and exact-output checks are in `validation/`. Raw request timings, IDs, finish reasons and acceptance counters are in `measurements/`; final factor checkpoint and training history in `modules/full/fusion_r56/`; merged export and dense feature shards persist remotely. `results/summary.json` includes setup/warmup timings, stop/cap strata, bootstrap intervals and checkpoint checksum; acceptance survival and full0–15 acceptance distributions are in the corresponding CSVs. No failed or nonmatching measurement contributes to the reported table.
'''
(R.parents[1]/'experiment_logs/2026-09-09_dflash_nanocoder.md').write_text(text)
