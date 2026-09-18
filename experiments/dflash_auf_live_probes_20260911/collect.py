from common import *
import numpy as np,csv
variants=['svd1','svd2','svd4','without_svd2','mean','centered','radial','tangent']
parent=R.parent/'dflash_auf_followup_20260911'
training=json.loads((parent/'results/body_summary.json').read_text())
out={};table=[]
for d in ['math','kicad','nanocoder']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())};metrics={};times={}
 for v in ['native','mapper']+variants:
  src=(parent if v in ['native','mapper'] else R)/'measurements'/f'{d}_{v}'
  if not src.exists():src=Path('/home/yashas.kotre/spec_decode/experiments')/R.name/'measurements'/f'{d}_{v}'
  parts=[json.loads(p.read_text()) for p in src.glob('*.json')];assert parts and all(p['complete'] for p in parts),(d,v)
  rows=sorted([x for p in parts for x in p['rows']],key=lambda x:x['group_id']);assert len(rows)==128 and len({x['group_id'] for x in rows})==128
  for x in rows:
   y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason'])
  times[v]=np.array([x['seconds'] for x in rows]);seconds=float(times[v].sum());n=sum(x['verification_iterations'] for x in rows);acc=sum(x['accepted_draft_tokens'] for x in rows)
  fit=0 if v=='native' else training['domains'][d]['metrics']['mapper']['training_seconds']
  m=dict(domain=d,variant=v,seconds=seconds,tokens_per_second=sum(len(x['output_ids']) for x in rows)/seconds,tau=1+acc/n,draft_only=acc/n,training_minutes=fit/60,new_training_minutes=0,source=str(src),acceptance_survival=(np.sum([x['accepted_by_position'] for x in rows],axis=0)/n).tolist())
  metrics[v]=m
 for v,m in metrics.items():
  ix=np.random.default_rng(42).integers(0,128,(10000,128))
  for base in ['native','mapper']:
   m['speedup_vs_'+base]=metrics[base]['seconds']/m['seconds'];m['ci95_vs_'+base]=np.quantile(times[base][ix].sum(1)/times[v][ix].sum(1),[.025,.975]).tolist()
  table.append(m)
 out[d]=metrics
put(R/'results/summary.json',dict(complete=True,domains=out))
lines=['# AUF mapper live mechanism interventions','','Frozen rank-56 AUF mappers; no new training. 128 heldout prompts per domain, unchanged target LoRA, greedy nonthinking vLLM/L40S. Output caps: Math/NanoCoder 2048, KiCad8192. Static matrix interventions are folded into the native fusion projection in BF16; constants are applied before RMSNorm. Radial/tangent projections include their runtime cost. Controls reuse completed matched benchmarks. Training means use the existing immutable training-only calibration (128 trajectories); no evaluation selection.','','| Domain / intervention | Tok/s | Speed/native | Speed/full AUF | Acceptance incl bonus | Inherited fit min | New fit min |','|---|---:|---:|---:|---:|---:|---:|']
for m in table:lines.append(f"| {m['domain']} / {m['variant']} | {m['tokens_per_second']:.2f} | {m['speedup_vs_native']:.4f}× | {m['speedup_vs_mapper']:.4f}× | {m['tau']:.4f} | {m['training_minutes']:.2f} | 0 |")
lines+=['','SVD uses the singular directions of BA, not factor columns. Mean is E_train[BAh]; centered is BAh minus that mean. Radial is u(uᵀμ)/(uᵀu), tangent is μ minus radial, u=F0h. Zero u maps radial to zero. Full latency, acceptance survival, paired-prompt bootstrap intervals, checkpoint hashes and calibration IDs are in machine-readable artifacts. Bootstrap intervals do not capture hardware/day variation. Target-shift live restoration and fresh low-rank fitting were omitted; sections6–7 excluded by request.']
(R/'results/report.md').write_text('\n'.join(lines)+'\n')
shared=Path('/home/yashas.kotre/spec_decode/experiments')/R.name/'results';shared.mkdir(parents=True,exist_ok=True)
import shutil
for f in (R/'results').glob('*'):shutil.copy2(f,shared/f.name)
