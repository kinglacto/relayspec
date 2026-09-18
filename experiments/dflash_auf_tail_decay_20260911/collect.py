from common import *
import numpy as np
results={};lines=['# Failure-relative exponential-tail fusion loss','','Weights are one through the first wrong proposal inclusive; afterward exp(-(j-f)/7), regardless of correctness. This is a custom hybrid, not unchanged DFlash decay. Same 4096 unique cached examples/domain,4096 response cap,2000 updates,8 sampled anchors,rank56 fusion only; final checkpoint. Hybrid-only vLLM evaluation, reusing completed native/hard-AUF controls where current-family controls are incomplete; comparisons use128prompts/domain,greedy nonthinking,2048/8192/2048 output caps. All conditions must match saved target AR tokens and finish reasons.','', '| Domain / variant | Tokens/s | Speed vs native [95% CI] | Speed vs AUF [95% CI] | Average acceptance incl. bonus | Draft-only length | Latency reduction vs native | Fit min / GPU-hours |','|---|---:|---|---|---:|---:|---:|---|']
rng=np.random.default_rng(42)
for d in ['math','kicad','nanocoder']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())};by={}
 for variant in ['native','auf','hybrid']:
  source=R/'measurements'/f'{d}_{variant}'
  chunks=[json.loads(p.read_text()) for p in source.glob('*_part*.json')]
  inherited=False
  if variant!='hybrid' and not (len(chunks)==2 and all(x['complete'] for x in chunks)):
   source=R.parent/'dflash_auf_followup_20260911/measurements'/f'{d}_{"mapper" if variant=="auf" else "native"}'
   chunks=[json.loads(p.read_text()) for p in source.glob('*_part*.json')];inherited=True
  assert len(chunks)==(4 if inherited else 2) and all(x['complete'] for x in chunks),(d,variant)

  rows=[x for c in chunks for x in c['rows']];assert len(rows)==128 and len({x['group_id'] for x in rows})==128
  rows.sort(key=lambda x:x['group_id'])
  for x in rows:
   y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason'])
  sec=sum(x['seconds'] for x in rows);v=sum(x['verification_iterations'] for x in rows);a=sum(x['accepted_draft_tokens'] for x in rows)
  by[variant]={'source':str(source),'inherited_control':inherited,'seconds':sec,'tokens_per_second':sum(len(x['output_ids']) for x in rows)/sec,'acceptance_length':1+a/v,'draft_only_length':a/v,'accepted_draft_tokens':a,'verification_iterations':v,'acceptance_survival':(np.sum([x['accepted_by_position'] for x in rows],axis=0)/v).tolist(),'rows':rows}
 train=json.loads((R/'modules'/d/'fusion_r56/summary.json').read_text());assert train['optimizer_steps']==2000 and train['trainable_parameters']==860160
 index=rng.integers(0,128,(10000,128))
 for variant,m in by.items():
  m['speedups']={};m['paired_prompt_intervals']={}
  for comp in ['native','auf']:
   m['speedups'][comp]=by[comp]['seconds']/m['seconds']
   numerator=np.array([x['seconds'] for x in by[comp]['rows']]);denominator=np.array([x['seconds'] for x in m['rows']]);m['paired_prompt_intervals'][comp]=np.quantile(numerator[index].sum(1)/denominator[index].sum(1),[.025,.975]).tolist()
  m['latency_reduction_vs_native']=1-m['seconds']/by['native']['seconds']
  def ratio(c):
   lo,hi=m['paired_prompt_intervals'][c];return f"{m['speedups'][c]:.4f}× [{lo:.4f}, {hi:.4f}]"
  cost=f"{train['training_seconds']/60:.2f} / {train['training_gpu_hours']:.3f}" if variant=='hybrid' else 'reused'
  lines.append(f"| {d}/{variant} | {m['tokens_per_second']:.2f} | {ratio('native')} | {ratio('auf')} | {m['acceptance_length']:.4f} | {m['draft_only_length']:.4f} | {100*m['latency_reduction_vs_native']:.2f}% | {cost} |")
 results[d]={'metrics':by,'training':train}
lines+=['','Speed ratios divide summed matched request times; these are standalone request-latency measurements, not saturated serving. Paired intervals resample prompts, not hardware/seed trials. Loading/warmup excluded from request timings. All1152 compared outputs (including inherited controls) match selected-target AR references; no target quality gain claimed. Source/checkpoint hashes and validation remain in the family.']
put(R/'results/summary.json',{'complete':True,'domains':results,'exact_requests':1152})
(R/'results/report.md').write_text('\n'.join(lines)+'\n');put(R/'results/COMPLETE.json',{'complete':True})
