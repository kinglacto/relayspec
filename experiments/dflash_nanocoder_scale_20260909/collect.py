from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent;O=R.parent/'dflash_nanocoder_20260909';ar=json.loads((O/'measurements/full_ar/ar.json').read_text())['rows']
paths={'native':R/'measurements/matched_native/native.json',**{tag:R/f'measurements/{tag}_fusion_r56/mapped.json' for tag in ['initial','control','long','scale']}}
data={k:json.loads(p.read_text()) for k,p in paths.items()};bad=[];out={}
for k,x in data.items():
 assert x['complete'] and len(x['rows'])==128
 for a,b in zip(ar,x['rows']):
  if (a['group_id'],a['output_ids'],a['finish_reason'])!=(b['group_id'],b['output_ids'],b['finish_reason']):bad.append({'condition':k,'group_id':b['group_id']})
(R/'results/exact_agreement.json').write_text(json.dumps({'disagreements':bad,'requests':640},indent=2));assert not bad,'Quarantine nonmatching results'
idx=np.random.default_rng(20260909).integers(0,128,size=(10000,128))
for k,x in data.items():
 rows=x['rows'];T=sum(r['seconds'] for r in rows);N=sum(len(r['output_ids']) for r in rows);A=sum(r['accepted_draft_tokens'] for r in rows);V=sum(r['verification_iterations'] for r in rows);P=sum(r['proposed_draft_tokens'] for r in rows)
 out[k]={'seconds':T,'tokens':N,'tokens_per_second':N/T,'tau':1+A/V,'draft_only_length':A/V,'acceptance_rate':A/P,'accepted':A,'iterations':V,'proposed':P,'setup_seconds':x['setup_and_warmup_seconds'],'cap_count':sum(r['finish_reason']=='length' for r in rows),'speedup_vs_ar_inherited':sum(r['seconds'] for r in ar)/T}
 for baseline in ['native','initial']:
  ref=np.array([r['seconds'] for r in data[baseline]['rows']]);den=np.array([r['seconds'] for r in rows]);out[k]['speedup_vs_'+baseline]=float(ref.sum()/den.sum());out[k]['ci95_vs_'+baseline]=np.quantile(ref[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist()
 out[k]['acceptance_survival']=(np.array([r['accepted_by_position'] for r in rows]).sum(0)/V).tolist()
train={tag:json.loads((R/f'modules/{tag}/fusion_r56/summary.json').read_text()) for tag in ['control','long','scale']}
pairwise={}
for variant, baseline in [('long','control'),('scale','control'),('scale','long')]:
 ref=np.array([r['seconds'] for r in data[baseline]['rows']]);den=np.array([r['seconds'] for r in data[variant]['rows']])
 pairwise[variant+'_vs_'+baseline]={'speedup':float(ref.sum()/den.sum()),'ci95':np.quantile(ref[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist()}
summary={'results':out,'training':train,'pairwise':pairwise,'exact_requests':640,'deployment_launched':False,'evaluation_selection':'All predeclared final checkpoints; exploratory reuse of128 prompts, not an independent held-out confirmation'};(R/'results/summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(out,indent=2))
