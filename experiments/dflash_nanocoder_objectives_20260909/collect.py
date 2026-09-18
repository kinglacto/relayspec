"""Collect complete native/uniform/decay/AUF measurements matching the active target."""
from pathlib import Path
import json,csv
import numpy as np
R=Path(__file__).resolve().parent
ar=json.loads((R.parent/'dflash_nanocoder_20260909/measurements/full_ar/ar.json').read_text())['rows']
paths={'native':'matched_native/native.json','uniform':'uniform_fusion_r56/mapped.json','decay7':'decay7_fusion_r56/mapped.json','auf':'auf_fusion_r56/mapped.json'}
data={k:json.loads((R/'measurements'/p).read_text()) for k,p in paths.items()}
R.joinpath('results').mkdir(exist_ok=True)
bad=[]
for k,v in data.items():
    assert v['complete'] and len(v['rows'])==128
    for a,b in zip(ar,v['rows']):
        if (a['group_id'],a['output_ids'],a['finish_reason'])!=(b['group_id'],b['output_ids'],b['finish_reason']):
            bad.append({'condition':k,'group_id':b['group_id']})
(R/'results/exact_agreement.json').write_text(json.dumps({'requests':512,'disagreements':bad},indent=2)+'\n')
assert not bad,'Quarantine nonmatching outputs'
idx=np.random.default_rng(20260909).integers(0,128,(10000,128));results={}
for k,v in data.items():
    rows=v['rows'];T=sum(x['seconds'] for x in rows);N=sum(len(x['output_ids']) for x in rows)
    A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows)
    s={'seconds':T,'tokens':N,'tokens_per_second':N/T,'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'iterations':V,'proposed':P,'setup_seconds':v['setup_and_warmup_seconds'],'cap_count':sum(x['finish_reason']=='length' for x in rows),'speedup_vs_ar_inherited':sum(x['seconds'] for x in ar)/T}
    for baseline in ['native','uniform']:
        ref=np.array([x['seconds'] for x in data[baseline]['rows']]);den=np.array([x['seconds'] for x in rows])
        s['speedup_vs_'+baseline]=float(ref.sum()/den.sum());s['ci95_vs_'+baseline]=np.quantile(ref[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist()
    assert sum(sum(x['accepted_by_position']) for x in rows)==A
    s['acceptance_survival']=(np.array([x['accepted_by_position'] for x in rows]).sum(0)/V).tolist();results[k]=s
fits={k:json.loads((R/f'modules/{k}/fusion_r56/summary.json').read_text()) for k in ['decay7','auf']}
for fit in fits.values():assert fit['optimizer_steps']==6756 and fit['supervised_tokens_global']==15727668
summary={'results':results,'training':fits,'exact_requests':512,'uniform_training_reference':'../dflash_nanocoder_dense_20260909/modules/dense/fusion_r56/summary.json','support_note':'eligible dense labels equal; AUF loss uses only supported prefix labels','deployment_launched':False}
(R/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (R/'results/acceptance_survival.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['condition','position','survival'])
    for k,s in results.items():
        for j,v in enumerate(s['acceptance_survival'],1):w.writerow([k,j,v])
print(json.dumps(results,indent=2))
