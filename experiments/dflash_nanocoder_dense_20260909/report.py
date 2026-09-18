"""Render the final dense-supervision experiment from verified artifacts."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent
s=json.loads((R/'results/summary.json').read_text());t=s['training']
a=json.loads((R/'results/resource_audit.json').read_text())
p=json.loads((R/'results/analysis_dense.json').read_text())
old=json.loads((R.parent/'dflash_nanocoder_scale_20260909/results/analysis_scale.json').read_text())
sparse_fit=json.loads((R.parent/'dflash_nanocoder_scale_20260909/modules/scale/fusion_r56/summary.json').read_text())
text=r'''# NanoCoder: dense token supervision for fusion LoRA

Dense coverage gives **1.0011× the sampled fit** (paired-prompt 95% interval **0.9952–1.0074×**): no convincing live speed improvement in this trial, despite modestly better fixed-prefix predictions.

Compare dense response-token coverage with the completed 18,016-example sampled-block fit. Both independently continue the same original fusion-r56 checkpoint for three epochs with the same optimizer and 6,756 updates. Every deployment target is BF16 Qwen3-4B plus the NanoCoder target LoRA.

## Models, data and initialization

Reuse the exact pinned model, adapter, prompt/tokenizer contract, target-generated rollouts and dense features from [the scaling study](2026-09-09_dflash_nanocoder_scaling.md): Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`, NanoCoder `f078bfc2722bdb7bf644906cc7d81662ab3de9d2`, native DFlash `b74e3a329c4d963783143b1e970d95b002be72bd`, CodeAlpaca `798c567f69c8f4b12fc191015e59ee34e9afe00d`. The adapter publisher's quantized training base differs from this BF16 runtime, consistently across conditions.

Training uses the same 18,016 deterministic source-train prompts, response cap 16,384, 5,260,572 generated response tokens, and cached BF16 target features after layers [1,9,17,25,33]. No new target rollouts or feature collection. Source-test evaluation remains the same 128 prompts, disjoint by mapper-training prompt hash; publisher target-training overlap is unknown. This is a drafting benchmark, not a coding-accuracy evaluation.

Start from the initial 4,096-example fusion checkpoint, SHA256 `796caf147d18fe6478c84db04ab60252692120be3cac46ceba699878aff3526b`, as did the sampled 18K comparator. Do not continue from that comparator. Reset optimizer/schedule. Fit only $B\in\mathbb R^{2560\times56}$ and $A\in\mathbb R^{56\times12800}$, with $c=N_0[(F_0+BA)h]$, alpha/r=1 and 860,160 parameters. Freeze the target, draft body, embeddings/head and normalization. Fold BA into BF16 F0 for inference.

## Exact dense objective

Let a response occupy positions $p,\ldots,p+T-1$. Its first token is the clean initial anchor under the existing DFlash contract. Choose deterministic anchors

$$\mathcal A=\{p+15j:p+15j<p+T-1,\quad j\ge0\}.$$

Each block contains the clean anchor plus 15 mask tokens (ID 151669). Labels at offset $k=1,\ldots,15$ predict $x_{a+k}$ when that position is in the response. Thus every response token after the first clean anchor contributes **exactly once per epoch**. There are no random token/anchor omissions, no duplicate CE labels within an epoch, and no prompt or padding loss. The first response token is not a draft prediction. This is dense token coverage through adjacent blocks, **not enumeration of every overlapping anchor window**; block alignment is deterministic across epochs.

There are **5,242,556 supervised labels per epoch** and **15,727,668 across three epochs**. The previous recipe sampled up to eight anchors/example/epoch, at most 120 label occurrences, with possible overlap and shorter boundary blocks. Dense tiling changes both coverage and anchor placement; this is not a pure comparison of density with an otherwise identical anchor distribution.

For microbatch $b$, the loss is

$$L_b=-\frac{\sum_i\sum_{a\in\mathcal A_i}\sum_{k=1}^{15}m_{iak}\log q_{A,B}(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_i\sum_{a\in\mathcal A_i}\sum_{k=1}^{15}m_{iak}}.$$

Use unchanged SpecForge DFlash attention masks, label alignment and hard-token CE at revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. No hidden MSE, teacher-logit KL, position decay or draft-body adaptation. The **custom components** are deterministic tiled anchor selection, bounded block iteration and weighted gradient accumulation. They are not an upstream official dense-training recipe.

Process up to 64 blocks per example per forward, retaining all needed preceding context. Omit masked future context beyond the current chunk's last label. If chunk $c$ has $D_c$ labels, accumulate $L_b=\sum_c(D_c/\sum_cD_c)L_{bc}$; never average unequal chunks uniformly. Backward each chunk before advancing. DDP synchronizes on the last chunk of each optimizer update. Two GPUs, microbatch two/GPU, accumulation two: $L_{step}=\frac14\sum_{g=1}^2\sum_{b=1}^2L_{gb}$. This retains the previous mean-of-microbatch normalization rather than globally weighting every dataset token equally.

Same shuffled shards/length buckets and seed 42; FP32 factors, BF16 forward; fused AdamW LR 1e−4, betas (0.9,0.999), eps 1e−8, weight decay zero, global gradient clipping 1, 5% warmup/cosine schedule. Three additional epochs, final checkpoint only, no dev selection. Bounded exact-coverage, direct CE, FP32 gradient-equivalence, 16K forward/backward and two-GPU optimizer checks precede the fit. Validation and custom-component provenance reside in `validation/` and `setup/`.

## Matched vLLM benchmark

Fresh native, sampled-18K and dense measurements use the same actual NanoCoder target, vLLM 0.28.0, L40S, 128 prompts, 2,048 output cap, thinking disabled, greedy temperature 0/top_p 1/top_k −1/seed 0 and 15 proposals. Per-request time includes prefill+decode, excludes setup/warmup/compilation, one active request per GPU. No training overlaps timed evaluation. These are standalone latency measurements, not concurrent serving throughput. Reuse actual-target AR token IDs/finish reasons and its prior timing; AR-relative multipliers inherit that earlier timing trial.

Speedup is the ratio of summed request times. Paired-prompt 95% intervals use 10,000 bootstrap samples, seed 20260909; they do not cover hardware-repeat or training-seed variability. Mean acceptance length $\tau=1+A/V$ includes the verifier token, draft-only length is $A/V$, and acceptance fraction is $A/P$, with $A$ accepted draft tokens, $V$ verification iterations, $P$ proposals.

| Condition | Tok/s | vs native | vs sampled | vs AR (inherited) | Mean τ | Acceptance fraction | Fit minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for k,label in [('native','Native'),('sparse','Sampled 18K'),('dense','Dense 18K')]:
    v=s['results'][k]
    minutes='—' if k=='native' else f"{(t if k=='dense' else sparse_fit)['training_seconds']/60:.1f}"
    text+=f"|{label}|{v['tokens_per_second']:.2f}|{v['speedup_vs_native']:.4f}×|{v['speedup_vs_sparse']:.4f}×|{v['speedup_vs_ar_inherited']:.4f}×|{v['tau']:.4f}|{100*v['acceptance_fraction']:.2f}%|{minutes}|\n"
text+=f"\nAll **{s['exact_requests']} speculative requests** match AR token IDs and finish reasons exactly. Dense fit: **{t['training_seconds']:.1f} seconds**, **{t['training_gpu_hours']:.4f} GPU-hours**, **{t['supervised_tokens_global']:,} supervised labels**. Epoch mean microbatch CE: "+' → '.join(f"{x['mean_batch_loss']:.4f}" for x in t['history'])+'.\n\n'
for baseline in ['native','sparse']:
    lo,hi=s['results']['dense']['ci95_vs_'+baseline];text+=f"Dense vs {baseline}: 95% paired-prompt interval **[{lo:.4f}, {hi:.4f}]×**.\n\n"
text+='## Fixed-prefix diagnostic\n\nSame saved 128-prompt features and 1,024 evenly spaced diagnostic anchors as the prior study; 13,370 valid label positions. This diagnostic sampling is separate from the dense training coverage. Its prefix lengths do not estimate the live verifier visitation distribution.\n\n| Model | CE | Top1 | All15 agreement | Fixed-prefix accepted draft tokens | Mean correction energy fraction |\n|---|---:|---:|---:|---:|---:|\n'
for label,z,mode in [('Native',p,'0.0'),('Sampled18K',old,'1.0'),('Dense18K',p,'1.0')]:
    v=z['stats'][mode];geom=f"{100*z['geometry']['correction_mean_energy_fraction']:.2f}%" if mode=='1.0' else '—'
    text+=f"|{label}|{v['ce']:.4f}|{100*v['top1']:.2f}%|{100*v['full15_agreement']:.2f}%|{v['mean_fixed_prefix_accepted_draft']:.4f}|{geom}|\n"
text+="\n## Interpretation\n\nDense training used 44.7 minutes versus 15.6 minutes for the sampled fit (2.87× fitting time). Its live throughput is only 0.11% higher and the paired-prompt interval includes no improvement. Mean live acceptance length changes from 5.2693 to 5.2810. The standalone speedup remains below the 1.10× mixture-deployment threshold; no mixture deployment is launched. The sampled comparator's fitting time is inherited from its completed study and is not charged to this run.\n\nAt identical diagnostic anchors, dense coverage repairs 254 sampled-fit wrong predictions but changes 194 correct ones to wrong. Prefix acceptance extends at 74 anchors, shortens at 42, and remains unchanged at 908/1,024. CE improves by 0.0225 and top-1 agreement by 0.45 percentage points. These are small prediction improvements; the uniformly placed diagnostic anchors differ from live verifier visits, so their roughly 2% prefix-length gain should not be substituted for the measured live acceptance or speed. Raw paired transitions are in `results/paired_probe.json`.\n\nCorrection geometry changes modestly: BA's top singular-direction energy is 77.56% (sampled: 83.99%), top-two energy 90.69% (94.38%), response mean-correction energy 73.58% (74.40%), and correction/native-fusion energy 1.91% (1.52%). This descriptive result is consistent with a somewhat richer/stronger correction, not evidence that it solves the remaining first-failure errors. No causal intervention is implied.\n\nFor this data, architecture, optimizer budget and dense-tiling recipe, eliminating supervision omissions does not materially improve deployment speed. This does not rule out other anchor distributions, objectives, architectures or workloads.\n\n"
text+=f"\nTotal allocation for this study, including bounded validation and evaluation: **{a['actual_gpu_hours']:.4f} GPU-hours**; peak **{a['peak_active_gpus']} GPUs**; allocation span **{a['allocation_span_seconds']/60:.1f} minutes**. The pre-existing cached-data cost is not charged again.\n\n"
text+='Interpret results as one predeclared recipe and seed on an already examined 128-prompt set. Dense supervision, increased label count and deterministic tiled anchor placement are coupled in this experiment. No coding-quality claim follows from speculative speed; exact matching preserves the target’s answers, including errors. Raw timings, acceptance survival, factors, fit summaries, diagnostics, pinned source hashes and resource records are retained under `experiments/dflash_nanocoder_dense_20260909`.\n'
(R.parents[1]/'experiment_logs/2026-09-09_dflash_nanocoder_dense.md').write_text(text)
