from common import *
import numpy as np
controls=json.loads((R.parent/'dflash_auf_followup_20260911/results/body_summary.json').read_text())['domains'];results={}
lines=['# Five full context maps: AUF versus uniform CE','', '| Domain | Loss | vs native | vs residual AUF mapper | Acceptance incl. bonus | Fit seconds (2 GPUs) | Parameters |','|---|---|---:|---:|---:|---:|---:|']
for d in ['math','kicad','nanocoder']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())}
 for o in ['maps_full','fusion_delta','body_r128']:
  chunks=[json.loads(p.read_text()) for p in (R/'measurements'/f'{d}_{o}_adapted').glob('*_part*.json')]
  assert len(chunks)==2 and all(x['complete'] for x in chunks)
  rows=[x for c in chunks for x in c['rows']];assert len(rows)==128 and len({x['group_id'] for x in rows})==128
  for x in rows:
   y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason'])
  t=json.loads((R/'modules'/f'{d}_{o}'/o/'summary.json').read_text());assert t['optimizer_steps']==2000 and t['trainable_parameters']==(36700160 if o=='body_r128' else 32768000)
  sec=sum(x['seconds'] for x in rows);v=sum(x['verification_iterations'] for x in rows);a=sum(x['accepted_draft_tokens'] for x in rows);p=sum(x['proposed_draft_tokens'] for x in rows) if all('proposed_draft_tokens' in x for x in rows) else None
  m={'seconds':sec,'tokens_per_second':sum(len(x['output_ids']) for x in rows)/sec,'acceptance_length':1+a/v,'draft_only_length':a/v,'acceptance_rate':a/p if p else None,'verification_iterations':v,'accepted_draft_tokens':a,'survival':(np.sum([x['accepted_by_position'] for x in rows],axis=0)/v).tolist(),'training':t,'exact_requests':128,'speedups':{k:controls[d]['metrics'][k]['seconds']/sec for k in ['native','mapper']}}
  results[d+'_'+o]=m;lines.append(f"| {d} | {o} | {m['speedups']['native']:.4f}× | {m['speedups']['mapper']:.4f}× | {m['acceptance_length']:.4f} | {t['training_seconds']:.2f} | {t['trainable_parameters']:,} |")
put(R/'results/summary.json',{'complete':True,'results':results,'controls':'inherited matching native and residual AUF timings, no new control measurement'})
(R/'results/report.md').write_text((R/'README.md').read_text()+'\n\n'+'\n'.join(lines)+'\n')
