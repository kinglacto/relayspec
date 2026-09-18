"""Readable matched scaling report; all-cell tables remain in root scaling.md."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'experiments/dflash_scaling_decay_20260913/results/paired_analysis.json').read_text())['rows']
text=r'''# AUF and decaying-CE data/anchor scaling

All96 cells have completed training and128-prompt Transformers evaluation. This is an empirical trade-off study: two intersecting sweeps, not a fitted or validated scaling law. Full results, including weaker settings, are in [scaling.md](../scaling.md).

## Intervention and training

For each active Qwen3-4B target LoRA (GSM8K, KiCad, NanoCoder), reuse its frozen target-generated response IDs and hidden-state cache. The target is always the adapted model. Each example includes its full prompt and up-to4096 generated response tokens. No target decoding or feature extraction was repeated for this sweep.

The five-W mapper has five independent2560×2560 matrices, initialized to identity, with frozen native fusion blocks Fᵢ and a frozen drafter:

\[
z=\sum_{i=1}^{5}F_iW_ih_i,\qquad G=[F_1W_1|\cdots|F_5W_5].
\]

It trains32,768,000 parameters. Export folds the matrices into the existing fusion weight G, so inference adds no separate mapper GEMM. The comparator is ordinary body LoRA r128, alpha256, dropout0 on q/k/v/o and gate/up/down projections in all five draft transformer blocks, excluding fusion:36,700,160 trainable parameters. Its adapters are merged for standalone inference. The backbone, embedding, and head remain frozen during both fits.

At4096 example presentations, vary requested anchors in{8,24,32,64,128}; at32 anchors, vary presentations in{4096,8192,12288,16384}. Each fit starts independently from the native drafter and runs one epoch over the specified cohort. GSM8K repeats after exhausting its compatible4096 unique cached questions; KiCad repeats only beyond15366 unique cached examples; NanoCoder has enough unique cached examples. These are not all unique-data scaling points.

Training uses canonical SpecForge DFlash block construction (block16, response masks, masked draft inputs), with cached target context. Anchors sample draft blocks; they do not imply all-token dense supervision. Two GPUs each process microbatch2 with two accumulation steps: global batch8, giving512/1024/1536/2048 optimizer updates. AdamW uses peak LR1e-4, zero weight decay, gradient clipping1,5% warmup and cosine decay, seed42. Final checkpoints are evaluated. Trainable weights are FP32 over a BF16 frozen draft. Exact source hashes and realized history are retained in each fit summary.

## Losses

For block b and position j∈{0,…,15}, let mᵦⱼ be the canonical valid-response mask, yᵦⱼ the target token, and ℓᵦⱼ=−log qᵦⱼ(yᵦⱼ). Position0 is the anchor and excluded by the canonical mask. AUF includes the first wrong prediction and excludes later positions:

\[
s_{bj}=\operatorname{stopgrad}\left[\prod_{k<j}
\mathbf1\{m_{bk}=0\;\lor\;\arg\max_vq_{bk}(v)=y_{bk}\}\right],
\qquad
L_{\rm AUF}=\frac{\sum_{b,j}m_{bj}s_{bj}\ell_{bj}}{\sum_{b,j}m_{bj}s_{bj}}.
\]

This is our objective override on SpecForge, not upstream author-released AUF code. The comparison leaves the upstream DFlash objective intact with gamma7:

\[
w_j=\exp[-\max(j-1,0)/7],\qquad
L_{\rm decay}=\frac{\sum_{b,j}m_{bj}w_j\ell_{bj}}{\sum_{b,j}m_{bj}w_j}.
\]

The implementation aggregates additive numerator/denominator terms over its objective chunks; gradient accumulation follows the training script. There is no MSE or hidden-state alignment term in either fit.

## Measurement and results

Single-request BF16 greedy/nonthinking Transformers on L40S,128 held-out prompts/domain, generation caps2048/8192/2048. Primary TPS is the arithmetic mean of each request's output-token count divided by timed generation seconds. Native-relative gain is100( meanTPS / nativeMeanTPS −1). Acceptance includes the verifier bonus token. Initialization and warmup are outside request timing. Output-agreement and output-length validity checks were waived, so these measurements alone do not establish exact output equivalence.

The table below shows the highest observed mean TPS within each architecture/loss/domain group, not an independently selected optimum. Every cell remains in the full report. Intervals use2000 paired-prompt bootstrap draws, seed42; they do not measure run-to-run hardware noise.

| Domain | Loss | Architecture | Examples | Anchors | Gain vs native | 95% prompt CI | Fit min | GPU-hours |
|---|---|---|---:|---:|---:|---|---:|---:|
'''
for d,title in [('math','GSM8K'),('kicad','KiCad'),('nanocoder','NanoCoder')]:
 for loss in ['AUF','Decaying CE']:
  for mapper,label in [(True,'Five W'),(False,'Body r128')]:
   cohort=[x for x in rows if x['domain']==d and x['loss']==loss and (x['architecture'] in ['maps','maps_full'])==mapper]
   x=max(cohort,key=lambda x:x['mean_rollout_tps']);lo,hi=x['native_gain_ci95']
   text+=f"| {title} | {loss} | {label} | {x['examples']} | {x['anchors']} | {x['speedup_pct_vs_native']:+.2f}% | [{lo:.2f}, {hi:.2f}]% | {x['training_seconds']/60:.2f} | {x['training_gpu_hours']:.4f} |\n"
text+='''
The five-W AUF results improve substantially with exposure on GSM8K and KiCad, while NanoCoder gains remain smaller and nonmonotonic. AUF does not universally dominate CE: KiCad's strongest observed CE body result exceeds its AUF counterpart, and mapper/body differences near the top are small. These observations support reporting domain-dependent trade-offs, not a universal superiority claim.

Fit time is per domain, not shared across the three targets. This sweep's marginal preparation cost equals fit cost because its caches already existed; historical cold-start generation/extraction is excluded, not assumed free. The paired-analysis artifact records summed request latency reduction, evaluation seconds/GPU-hours and prompt intervals for all96 cells. Cost plots retain dominated cells. Repeated measurements of close frontier candidates remain required before treating their ordering as stable.

## Reproduction artifacts

- AUF: `experiments/dflash_scaling_transformers_20260912/` (mapper fits referenced by `setup/mapper_manifest.json`).
- CE: `experiments/dflash_scaling_decay_20260913/`.
- Reused4096×32 evaluations: original Transformers AUF and `dflash_decay32_20260912` families.
- Raw128-request rows: each family's `measurements/`; optimizer/source provenance: `modules/**/summary.json`.
- Regenerate: `scripts/report_scaling.py`, `scripts/analyze_scaling.py`, `scripts/plot_scaling.py`, `scripts/report_scaling_experiment.py`.
'''
text+='\n## Realized sampled blocks\n\nCounts below are exact from response-mask eligibility. Label presentations are expectations under uniform anchor sampling; actual sampled offsets and AUF retained-prefix counts were not logged. No unique-token coverage claim is made.\n\n| Domain | Presentations | Requested anchors | Actual sampled blocks | Expected valid label presentations |\n|---|---:|---:|---:|---:|\n'
for d in ['math','kicad','nanocoder']:
 p=ROOT/f'experiments/dflash_scaling_decay_20260913/results/{d}_supervision.json'
 if not p.exists():continue
 for x in json.loads(p.read_text()):
  text+=f"| {d} | {x['presentations']} | {x['anchors']} | {x['sampled_valid_blocks']:,} | {x['expected_valid_label_presentations']:,.0f} |\n"
(ROOT/'experiment_logs/2026-09-13_dflash_matched_scaling.md').write_text(text)
