"""Build the final mechanistic report from validated 128-prompt measurements."""
from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent

def main():
 gate=json.loads((R/'validation/math_full.json').read_text());assert gate['passed'] and gate['count']==128
 variants={}
 for v in ['original','constant','centered','full']:
  side='native' if v in ['original','constant'] else 'mapped'
  variants[v]=json.loads((R/f'measurements/math_full_{v}/{side}.json').read_text())['rows']
 original=variants['original'];base=np.array([x['seconds'] for x in original]);indices=np.random.default_rng(20260908).integers(0,128,size=(10000,128));summary={}
 for v,rows in variants.items():
  assert [x['group_id'] for x in rows]==[x['group_id'] for x in original]
  A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows)
  C=np.sum([x['accepted_by_position'] for x in rows],axis=0);assert C.sum()==A
  times=np.array([x['seconds'] for x in rows]);ci=np.quantile(base[indices].sum(1)/times[indices].sum(1),[.025,.975]).tolist()
  summary[v]={'seconds':times.sum().item(),'tokens':sum(len(x['output_ids']) for x in rows),'tau':1+A/V,'draft_only_acceptance':A/V,'accepted':A,'proposed':P,'iterations':V,'acceptance_rate':A/P,'speedup':base.sum().item()/times.sum().item(),'speedup_ci':ci,'acceptance_survival':(C/V).tolist(),'exact_prompts':128}
 moments=json.loads((R/'mechanism/moments.json').read_text())
 (R/'results').mkdir(exist_ok=True);(R/'results/math.json').write_text(json.dumps({'variants':summary,'moments':moments,'bootstrap':{'replicates':10000,'seed':20260908}},indent=2)+'\n')
 table=['| Correction | Seconds | Tok/s | Tau | Accepted/proposed | vs original (95% CI) |','|---|---:|---:|---:|---:|---:|']
 for v,x in summary.items():table.append(f"| {v} | {x['seconds']:.3f} | {x['tokens']/x['seconds']:.2f} | {x['tau']:.4f} | {x['accepted']}/{x['proposed']} | {x['speedup']:.4f}× [{x['speedup_ci'][0]:.4f}, {x['speedup_ci'][1]:.4f}] |")
 body=r'''# Constant and context-dependent components of math fusion adaptation

All four conditions match the fixed math-target AR reference on **128/128 prompts**, token IDs and finish reasons (512 comparisons). This is a post-training intervention on one learned fusion adapter, not a new adapter-training comparison.

## Method and provenance

Reuse Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`, target LoRA `witcheer/qwen3-4b-gsm8k-grpo` revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`, DFlash revision `b74e3a329c4d963783143b1e970d95b002be72bd`, and the seed-42 fusion-r56 adapter from the rank study. The same math target LoRA is used in every condition.

Concatenate target layers [1,9,17,25,33] into h∈R^12800. Original fusion F0∈R^(2560×12800) precedes frozen RMSNorm. The learned raw update is ΔF=BA, with B∈R^(2560×56), A∈R^(56×12800), and 860,160 trainable parameters. Let F* denote its deployed BF16 merged fusion weight. Compute a training-only mean correction:

\[
\mu=\frac1N\sum_{t\in\text{training cache}}BAh_t.
\]

Use all 930,941 prompt-plus-response positions in the existing 4,096-example dense training cache; no evaluation features enter μ. Accumulate z=Ah first/second moments in FP64, with FP32 A,h products. No dense input covariance is materialized. Response-only moments are descriptive and do not choose the primary intervention. Runtime adds the FP32-derived μ cast to the fusion dtype, BF16.

Before the same frozen RMSNorm, the four inputs are

\[
F_0h+0,\quad F_0h+\mu,\quad F_*h-\mu,\quad F_*h+0.
\]

These are original, constant, centered and full respectively. Every condition executes the same added-vector operation, including zero controls, so the new runtime overhead is shared. The learned matrices are already merged for centered/full. The constant stores 2,560 values (10,240 raw FP32 bytes), but **inherits the source fusion training cost**; it was not trained directly as a bias-only model. Removing the mean is an intervention, not a separately optimized model. RMSNorm and subsequent draft computation are nonlinear, so speed gains need not add.

The raw-update energy identity is

\[
\mathbb E\|BAh\|^2=\|\mu\|^2+\mathbb E\|BAh-\mu\|^2.
\]

It describes the pre-export FP32 update. BF16 merging/forward rounding means it is not an exact energy decomposition of the deployed matrix difference F*−F0.

## Inherited training recipe

The source fit uses 4,096 seed-42 GSM8K training questions, adapted-target greedy rollouts capped at4,096 tokens, and dense persistence of the five target layers. Training labels are target-generated tokens, not ground-truth answers. At each forward, sample eight response anchors per example without replacement. Input each anchor block as [x_a,MASK×15], with strictly preceding target context and upstream DFlash block attention. For valid response positions:

\[
\mathcal L=-\frac1{|\mathcal V|}\sum_{(a,k)\in\mathcal V}\log p_\theta(x_{a+k}\mid h_{<a},[x_a,\mathrm{MASK}^{15}]),\qquad k=1,\ldots,15.
\]

Use pinned SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, no loss decay, MSE or KL. Train only fusion LoRA A/B (alpha=rank, zero B/random A, no dropout/bias); freeze the body, norm, embedding and head. Two GPUs, microbatch2/GPU, accumulation2 give effective batch8; average four locally token-normalized microbatch losses. Three epochs give1,536 updates; final checkpoint, no dev selection. Fused AdamW LR1e−4, betas(.9,.999), eps1e−8, weight decay0, clip1,5% warmup/cosine decay, FP32 trainables/BF16 forward, seed42. Source training-loop time179.799 seconds on two GPUs. The [rank report](2026-09-07_dflash_lora_rank.md) supplies the full inherited data/cost record.

## Evaluation

Use the rank study's fixed128 fresh held-out GSM8K test questions (seed20260907), identical brief-reasoning/####-answer prompts and model inputs to the workload study. vLLM0.28.0+cu129 on node06 NVIDIA L40S; one condition per GPU, four GPUs maximum. Temperature0, top-p1, top-k−1, seed0, thinking disabled, cap2,048, context5,120,15 proposals. FLASH_ATTN, compilation0, FULL_DECODE_ONLY graphs, batch-invariant execution, synchronous scheduler, max sequences16, batched-token budget8,192, memory fraction.8, prefix cache off. Target LoRA wrapper objects remain isolated from frozen draft embedding/head weights.

Time single requests including prefill/decode; exclude startup, warmup, cold JIT and counter queries. Speedup is the ratio of summed fresh original/full-condition request times. Existing AR outputs establish correctness; no new AR timings are claimed. Tau=1+accepted proposals/verification iterations; draft-only length=tau−1. Per-position survival counts sum to accepted proposals and are monotone. Paired prompt bootstrap uses10,000 resamples, seed20260908; intervals describe prompt variation conditional on this trial, not independent hardware repetitions.

## Results

'''+ '\n'.join(table)+'\n\n'
 body+=f"The average correction accounts for **{moments['all']['constant_energy_fraction']*100:.2f}%** of raw update energy over all cached positions and **{moments['response']['constant_energy_fraction']*100:.2f}%** over response positions. Moment extraction took {moments['seconds']:.3f} CPU seconds; no new gradient training was performed.\n\n"
 body+='The acceptance and timing results test whether this fitted update needs context dependence. They do not establish that every low-rank adapter is a constant offset, that a directly trained bias would match this result, or that the same mechanism holds outside math. Full per-position survival, counters and confidence intervals are in `experiments/dflash_kicad_mechanism_20260908/results/math.json`. Raw outputs remain under `measurements/math_full_*`; source factors, means and hashes under `mechanism/`. Scripts `math_moments.py`, `mechanism_runtime_r2.py`, `math_eval.py`, `collect_math.py` and `report_math.py` reproduce the intervention and analysis. Remote family: `/tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mechanism_20260908`. Slurm GPU jobs29374–29377; CPU moment job29355. Allocation costs are reconciled separately in the root ledger and family GPU-usage JSON.\n'
 (R.parents[1]/'experiment_logs/2026-09-08_dflash_fusion_mechanism.md').write_text(body)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
