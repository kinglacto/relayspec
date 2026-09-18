"""Collect only complete, exact-target-matching dense/sampled/native measurements."""
from pathlib import Path
import json,csv
import numpy as np
R=Path(__file__).resolve().parent
ar=json.loads((R.parent/'dflash_nanocoder_20260909/measurements/full_ar/ar.json').read_text())['rows']
paths={'native':'matched_native/native.json','sparse':'sparse_fusion_r56/mapped.json','dense':'dense_fusion_r56/mapped.json'}
data={k:json.loads((R/'measurements'/p).read_text()) for k,p in paths.items()}
R.joinpath('results').mkdir(exist_ok=True)
bad=[]
for k,v in data.items():
    assert v['complete'] and len(v['rows'])==128
    for a,b in zip(ar,v['rows']):
        if (a['group_id'],a['output_ids'],a['finish_reason'])!=(b['group_id'],b['output_ids'],b['finish_reason']):
            bad.append({'condition':k,'group_id':b['group_id']})
(R/'results/exact_agreement.json').write_text(json.dumps({'requests':384,'disagreements':bad},indent=2)+'\n')
assert not bad,'Quarantine nonmatching outputs'
idx=np.random.default_rng(20260909).integers(0,128,(10000,128));results={}
for k,v in data.items():
    rows=v['rows'];T=sum(x['seconds'] for x in rows);N=sum(len(x['output_ids']) for x in rows)
    A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows)
    s={'seconds':T,'tokens':N,'tokens_per_second':N/T,'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'iterations':V,'proposed':P,'setup_seconds':v['setup_and_warmup_seconds'],'cap_count':sum(x['finish_reason']=='length' for x in rows),'speedup_vs_ar_inherited':sum(x['seconds'] for x in ar)/T}
    for baseline in ['native','sparse']:
        ref=np.array([x['seconds'] for x in data[baseline]['rows']]);den=np.array([x['seconds'] for x in rows])
        s['speedup_vs_'+baseline]=float(ref.sum()/den.sum());s['ci95_vs_'+baseline]=np.quantile(ref[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist()
    s['acceptance_survival']=(np.array([x['accepted_by_position'] for x in rows]).sum(0)/V).tolist();results[k]=s
fit=json.loads((R/'modules/dense/fusion_r56/summary.json').read_text())
assert fit['optimizer_steps']==6756 and fit['supervised_tokens_global']==15727668
summary={'results':results,'training':fit,'exact_requests':384,'sampling_design':'Adjacent15-label blocks; exactly one label per response token after first anchor per epoch','deployment_launched':False}
(R/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (R/'results/acceptance_survival.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['condition','position','survival'])
    for k,s in results.items():
        for j,v in enumerate(s['acceptance_survival'],1):w.writerow([k,j,v])
print(json.dumps(results,indent=2))
