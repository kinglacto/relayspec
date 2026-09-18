"""Consolidate the original 4096-example/32-anchor/one-epoch standalone ablation."""
from pathlib import Path
import json,datetime
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/'experiments'/p).read_text())
base=read('dflash_transformers_20260912/results/rerun_table.json')
ce=read('dflash_decay32_20260912/results/table.json')
joint=read('dflash_jointw32_20260912/results/table.json')
names={'maps_full':'Five full W','fusion_delta':'Full fusion ΔF','body_r128':'Body LoRA r128','maps_r28':'Five BA r28','maps_r56':'Five BA r56','maps_r128':'Five BA r128','joint':'Joint 1-W'}
params={'maps_full':32768000,'fusion_delta':32768000,'body_r128':36700160,'maps_r28':716800,'maps_r56':1433600,'maps_r128':3276800,'joint':163840000}
rows={}
for x in base:
 if x['method'] not in names:continue
 if not x['complete'] or x['prompts']!=128:continue
 rows[x['domain'],'AUF',x['method']]=dict(tps=x['tokens_per_second'],gain=100*(x['tps_speedup_vs_native']-1),ar=x['tps_speedup_vs_ar'],accept=x['mean_acceptance_length'],fit=x['original_fit_seconds'],gpuh=x['original_fit_gpu_hours'])
for loss,source in [('Decaying CE (γ = 7)',ce),('joint',joint)]:
 for x in source:
  if x['prompts']!=128 or x['speedup_pct_vs_native'] is None:continue
  kind='joint' if loss=='joint' else x['architecture'];objective=('AUF' if x['architecture']=='joint_auf' else 'Decaying CE (γ = 7)') if loss=='joint' else loss
  rows[x['domain'],objective,kind]=dict(tps=x['mean_rollout_tps'],gain=x['speedup_pct_vs_native'],ar=1+x['speedup_pct_vs_ar']/100,accept=x['acceptance_length'],fit=x['training_seconds'],gpuh=x['training_gpu_hours'])
lines=['# Original standalone architecture × loss ablation','',f'Updated {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}. **{len(rows)}/42 trained-variant evaluations complete; {42-len(rows)} required.** All six AR/native controls are complete.','',
'Includes all seven architectures × two losses × three datasets. This is the original matched ablation: **4,096 training examples, 32 sampled anchors, one epoch**, same cached training data and response cap (4,096 tokens) within each dataset. Training-data/anchor scaling belongs to the separate scaling study.','',
'**Evaluation:** Transformers, 128 held-out prompts per dataset, active target LoRA, greedy/non-thinking, BF16/default SDPA. Generation caps: GSM8K 2,048; KiCad 8,192; NanoCoder 2,048. Speedup uses the arithmetic mean of tokens/s per rollout: `100 × (mean_TPS_method / mean_TPS_native − 1)`. AR multipliers use matching-domain AR. Acceptance is produced tokens per verification step including the bonus token. Parameters are trainable adaptation parameters, not total model size. Fit time is measured training time, excluding data preparation and evaluation.','',
'Completed rows are sorted by **descending speedup versus native within each dataset/loss group**. **Required** means no complete 128-prompt result is available; missing results are not zeros. No results from the earlier vLLM measurements are included.','']
for d,label in [('math','GSM8K'),('kicad','KiCad'),('nanocoder','NanoCoder')]:
 lines += [f'## {label}','']
 controls={x['method']:x for x in base if x['domain']==d and x['method'] in ['ar','native']}
 ar,native=controls['ar'],controls['native']
 lines += [f"Controls: **AR {ar['tokens_per_second']:.2f} tokens/s; native DFlash {native['tokens_per_second']:.2f} tokens/s ({native['tps_speedup_vs_ar']:.3f}× AR)**. Native acceptance: **{native['mean_acceptance_length']:.3f}**. Both evaluated on 128 prompts; no adaptation fit.",'']
 for loss in ['AUF','Decaying CE (γ = 7)']:
  lines += [f'### {loss}','','| Architecture | Status | Speedup vs native | × AR | Mean tokens/s | Acceptance | Trainable params | Fit time (min) | Fit GPU-hours |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
  keys=sorted(names,key=lambda k:( (d,loss,k) not in rows, -rows.get((d,loss,k),{}).get('gain',0)))
  for kind in keys:
   x=rows.get((d,loss,kind))
   if x:lines.append(f"| {names[kind]} | Complete | **{x['gain']:+.2f}%** | {x['ar']:.3f}× | {x['tps']:.2f} | {x['accept']:.3f} | {params[kind]:,} | {x['fit']/60:.2f} | {x['gpuh']:.4f} |")
   else:lines.append(f'| {names[kind]} | **Required** | — | — | — | — | {params[kind]:,} | — | — |')
  lines.append('')
mse_path=R/'experiments/dflash_reconstruction_20260913/results/table.json'
if mse_path.exists():
 lines += ['## Additional loss: feature/context reconstruction (MSE)', '', 'Same five-W architecture, 4,096 examples, one epoch and 512 updates. Reconstruction uses 32 sampled positions rather than 32 draft blocks, and Transformers-extracted paired features; earlier AUF used vLLM features. Thus this compares practical training objectives with documented supervision/backend differences.', '', '| Domain | Speedup vs native | Change vs AUF | × AR | Mean tokens/s | Acceptance | Trainable params | Fit seconds | Fit GPU-hours |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in json.loads(mse_path.read_text()):
  lines.append(f"| {x['domain']} | {x['speedup_pct_vs_native']:+.2f}% | {x['speedup_pct_vs_auf']:+.2f}% | {x['speedup_vs_ar']:.3f} | {x['mean_rollout_tps']:.2f} | {x['acceptance']:.3f} | {x['parameters']:,} | {x['training_seconds']:.2f} | {x['training_gpu_hours']:.4f} |")
 lines += ['', 'Source and exact recipe: [reconstruction experiment](experiment_logs/2026-09-13_dflash_reconstruction.md). Fitting excludes paired feature extraction; no draft-body backpropagation is required.', '']
lines+=['## Architecture and provenance notes','',
'- **Five full W:** five separate 2,560 × 2,560 maps before frozen fusion; identity initialized, folded into fusion at inference.',
'- **Joint 1-W:** one 12,800 × 12,800 map on the concatenated five context vectors, before frozen fusion; identity initialized.',
'- **Full fusion ΔF:** a full additive matrix on fusion, not a BA factorization.',
'- **Five BA:** separate low-rank replacement maps at the indicated rank; distinct from a residual fusion LoRA.',
'- **Body LoRA r128:** attention/MLP adapters; fusion is excluded.',
'- **AUF:** existing detached strict-prefix supervision including the first failure. **Decaying CE:** upstream DFlash positional weighting with γ = 7; same 32-anchor recipe here.',
'', 'Sources: [original AUF/controls](experiments/dflash_transformers_20260912/results/rerun_table.json), [decaying CE](experiments/dflash_decay32_20260912/results/table.json), [joint 1-W](experiments/dflash_jointw32_20260912/results/table.json). Regenerate with `python3 scripts/report_ablation.py` after collecting fresh results.','']
(R/'ablation.md').write_text('\n'.join(lines));print(f'Wrote ablation.md: {len(rows)}/42 complete')
