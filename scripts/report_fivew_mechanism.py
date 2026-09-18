from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'experiments/dflash_ready_20260913';rows=json.loads((R/'results/probes.json').read_text());tasks={t['name']:t for t in json.loads((R/'setup/probe_tasks.json').read_text())['tasks'] if t['stage']=='intervention'}
fits={x['domain']:x['original_fit_seconds']/60 for x in json.loads((ROOT/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text()) if x['method']=='maps_full'}
s=r'''# Five-W AUF: mechanistic interventions

Partial experiment; completed live interventions are shown below. Remaining KiCad probes were cancelled by the user; completed outputs are retained. GSM8K/NanoCoder rank, subspace and timing-repeat results are reported as available. No conclusion is based on an incomplete intervention.

## Model and training

The active target is Qwen3-4B with the corresponding GSM8K, KiCad or NanoCoder target adapter. The frozen native DFlash drafter receives five target-layer vectors, in the pinned checkpoint's order. Each vector has width2560. For frozen fusion blocks $F_i$ and trained full matrices $W_i$,

$$z_0=\sum_{i=1}^5F_i h_i,\quad z=\sum_{i=1}^5F_iW_i h_i,\quad u=N(z).$$

Only the five identity-initialized $W_i\in\mathbb R^{2560\times2560}$ were fitted:32,768,000 trainable parameters. All other drafter parameters were frozen. Inference folds each $F_iW_i$ into the existing fusion matrix.

The fixed checkpoints use4096 cached training examples/domain, one epoch,32 requested sampled anchors/example, block size16, response cap4096, global batch8 (two examples/GPU, two GPUs, accumulation2),512 optimizer updates, seed42, AdamW learning rate$10^{-4}$, zero weight decay,5% warmup followed by cosine decay, and gradient norm clipping at1. Each domain's target generated its cached training sequences. Requested anchors are blocks, not dense supervision of every token.

For block$a$, valid-position mask$m_{aj}$, target-generated label$y_{aj}$, and draft distribution$q_{aj}$, the implemented accept-until-fail objective is

$$c_{aj}=\mathbf1[\arg\max_vq_{aj}(v)=y_{aj}\ \lor\ m_{aj}=0],\qquad s_{aj}=\operatorname{stopgrad}\!\left(\prod_{k<j}c_{ak}\right),$$
$$L_{\rm AUF}=\frac{\sum_{a,j}m_{aj}s_{aj}[-\log q_{aj}(y_{aj})]}{\sum_{a,j}m_{aj}s_{aj}}.$$

The first wrong token remains supervised; later positions in that block are excluded. The mask is recomputed from the current model and receives no gradient. Reduction is within each microbatch across its objective chunks, followed by the implemented gradient-accumulation/DDP average; it is not a global dataset-level ratio. This is our modification to pinned SpecForge's DFlash block objective, not an upstream-released AUF objective.

## Interventions and measurement

Write $D_i=W_i-I$ and $\delta=z-z_0$. Whole-map truncation uses $[W_i]_r$; identity-preserving truncation uses $I+[D_i]_r$. Both use FP32 SVD followed by BF16 folded exports. Whole-map truncation removes most of the identity path, so its failure cannot establish that the learned correction requires high rank.

The exact algebraic reparameterization exports $F_i+F_i(W_i-I)$ without fitting new parameters. Algebraic equivalence does not imply bitwise equality after FP32 evaluation/BF16 rounding. Do not attribute observed differences between these exports to learned capacity or optimization.

RMSNorm uses the actual gain vector and epsilon, $N(z)=g\odot z/\sqrt{\|z\|^2/d+\epsilon}$. Radial and perpendicular interventions use $\delta_\parallel=(\delta^Tz_0)/(\|z_0\|^2+\epsilon_p)z_0$ and $\delta_\perp=\delta-\delta_\parallel$. Dynamic hooks also execute native/full controls to expose hook overhead. Static strength, layer-removal and bank-swap interventions remain folded into dense fusion.

Each completed row uses128 held-out prompts, Transformers, one request/GPU, L40S, BF16 SDPA, greedy decoding with thinking disabled, and response caps2048/8192/2048. The active target adapter stays fixed when the mapper bank changes. Timing synchronizes GPU work and excludes model loading/warmup. Primary gain is the ratio of arithmetic mean per-rollout TPS to the corresponding fresh native-control mean, minus one. Acceptance includes the bonus token per verification step. Output-agreement and output-length validity checks were waived; timings do not establish bitwise losslessness.

Retention is $R=(T_0-T_r)/(T_0-T_*)$, where each $T$ sums per-request seconds. Intervals use2000 paired-prompt bootstrap draws with seed42; they do not measure run-to-run GPU noise. Repeated timing controls are included below; a single run crossing98% does not establish stable retention. These dense-folded timing tests do not demonstrate a faster low-rank kernel. Calibration uses training examples only; repeated inspection of the evaluation cohort makes the mechanism findings exploratory.

## Completed live results

| Domain | Intervention | Mean TPS | Gain vs native | Acceptance | Retained reduction | Original fit min | Original params |
|---|---|---:|---:|---:|---:|---:|---:|
'''
for x in sorted(rows,key=lambda x:(x['domain'],x['intervention'])):
 import re
 repeat=re.match(re.escape(x['domain'])+r'_repeat(\d+)_(.*)',x['intervention'])
 t=tasks.get(repeat.group(2) if repeat else x['intervention']);cmd=t['export'] if t else [];fit=float(cmd[cmd.index('--training-seconds')+1])/60 if cmd else fits[x['domain']]
 label=cmd[cmd.index('--kind')+1] if cmd else x['intervention'];params=0 if label=='native' else 32768000
 if label=='native':fit=0.
 if t:
  for k,v in t['options'].items():label+=f' {k}={v}'
 if repeat:label+=f' (repeat {repeat.group(1)})'
 gain=x.get('gain_pct_vs_native');ret=x.get('retained_latency_reduction');acc=x['acceptance']
 s+=f"| {x['domain']} | {label} | {x['mean_rollout_tps']:.2f} | {gain:+.2f}% | {acc:.3f} | {ret:.3f} | {fit:.2f} | {params:,} |\n" if None not in [gain,ret,acc,fit] else f"| {x['domain']} | {label} | {x['mean_rollout_tps']:.2f} | Pending controls | {acc} | Pending | {fit} | {params:,} |\n"
s+='\nOriginal fit time is inherited checkpoint cost, not probe execution time; native controls require no fit. Raw JSON supplies request times, confidence intervals and preparation provenance.\n\n## Current evidence\n\nWhole-W rank1/2 truncation sharply reduces acceptance in the completed GSM8K/NanoCoder tests. Preserving the identity path performs better, but rank1/2 do not preserve98% of full-mapper latency reduction. Higher-rank and subspace interventions show substantial timing variability: GSM8K delta-rank128 retained about95.1% and99.6% in the two matched repeat rounds, so a robust98% threshold is not established by its initial point estimate. Reparameterized export differences, especially on NanoCoder, require numerical/timing interpretation; they are not evidence for a new architecture benefit.\n\n## Reproduction artifacts\n\nDrivers and exports: `experiments/dflash_ready_20260913/` and `experiments/dflash_fivew_probes_20260912/probes.py`. Training: `experiments/dflash_auf32_20260912/{model,train,objectives}.py`. Tasks and audited releases: ready-family `setup/probe_tasks.json`, `setup/launch_plan.json`, and `validation/`. Raw outputs: `measurements/`; merged metrics and intervals: `results/probes.json`. Run `report_probes.py`, then `scripts/report_fivew_mechanism.py` to refresh this report.\n'
s+=r'''
## Paired-feature geometry and optimization

Geometry uses64 distinct cached training examples per domain and16 evenly spaced response positions each (1,024 tokens). The same target-generated token IDs are teacher-forced through base and adapted targets; there is no new decoding. Layer IDs are1/9/17/25/33. These base forwards are offline diagnostics, never a deployed target. With $t=\sum_iF_i(h_i^{LoRA}-h_i^{base})$, compare its tokenwise cosine with $\delta$ against a shuffled-token control. The RMSNorm linearization is

$$J_N(z_0)=\operatorname{diag}(g)\left(I/s-z_0z_0^T/(d s^3)\right),\quad s=\sqrt{\|z_0\|^2/d+\epsilon}.$$

| Domain | Radial energy fraction | Jacobian relative error | cos(correction, shift) | Shuffled cosine | Geometry prep seconds | Original fit min |
|---|---:|---:|---:|---:|---:|---:|
'''
for d in ['math','nanocoder']:
 g=json.loads((R/f'results/{d}_geometry.json').read_text())
 s+=f"| {d} | {g['radial_energy_fraction']:.4f} | {g['jacobian_relative_error']:.4f} | {g['shift_cosine_mean']:.4f} | {g['shift_cosine_shuffled']:.4f} | {g['preparation_seconds']:.2f} | {fits[d]:.2f} |\n"
s+=r'''
The shuffled cosines are close to the aligned cosines: these measurements do not support a strong token-specific reversal/recovery explanation. Radial energy is nonzero, and the finite-correction Jacobian approximation has noticeable error; neither an energy fraction nor a cosine predicts speedup by itself. Live radial/perpendicular, fixed fusion/shift-subspace and strength interventions in the table supply the causal tests. Exact tokenwise shift projection with a second live base model was not run: the fixed training-derived shift projector tests alignment at ordinary deployment cost, as permitted by the probe plan.

For $G_i=F_iW_i$ and $H_i=\partial L/\partial G_i$, plain SGD induces

$$\Delta G_i=-\eta F_iF_i^T H_i.$$

This algebraic identity is distinct from an explanation for AdamW training outcomes. We capture one actual AUF objective gradient at the fitted checkpoint, on the first canonical microbatch with32 anchors and seed42000. At identical effective weights, compare one zero-moment AdamW update in W coordinates against one directly in G coordinates (learning rate$10^{-4}$, epsilon$10^{-8}$, clipping1, weight decay0). Both coordinate systems apply their own clipping. No optimizer history or further training trajectory is simulated.

| Domain | Max SGD identity relative error | Effective Adam update cosine range (5 layers) | W/direct update norm ratio range | Analysis seconds | Original fit min |
|---|---:|---|---|---:|---:|
'''
for d in ['math','nanocoder']:
 g=json.loads((R/f'results/{d}_gradient_analysis.json').read_text());a=g['layers'];cs=[v['adam_effective_update_cosine'] for v in a];ns=[v['adam_effective_update_norm_ratio'] for v in a]
 s+=f"| {d} | {max(v['sgd_identity_relative_error'] for v in a):.2e} | {min(cs):.3f}–{max(cs):.3f} | {min(ns):.2f}–{max(ns):.2f} | {g['analysis_seconds']:.2f} | {fits[d]:.2f} |\n"
s+='\nThe coordinate systems produce different effective update directions and magnitudes. That supports parameterization-dependent optimization, but does not prove why one trained checkpoint wins. Geometry/gradient diagnostics have no standalone speed multiplier. A matched training trajectory and inherited Adam-state transformation remain a separate optional study, not a result here. Full per-layer spectra, principal-angle overlaps/random controls, conditioning and gradient energies are retained in `results/*_geometry.json`, `results/*_rank_calibration.json`, and `results/*_gradient_analysis.json`. The KiCad gradient extension was cancelled by the user.\n'

(ROOT/'experiment_logs/2026-09-13_dflash_fivew_mechanism.md').write_text(s)
