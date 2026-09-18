"""Exact-token audit and paired-prompt uncertainty for the fresh confirmation set."""
from common import *
from confirmation import path,PRIMARY,TARGETS
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
import numpy as np

def interval(a,b):
    rng=np.random.default_rng(20260907);ii=rng.integers(0,len(a),(10000,len(a)))
    ratios=np.array(a)[ii].sum(1)/np.array(b)[ii].sum(1)
    return [float(x) for x in np.quantile(ratios,[.025,.975])]
def main():
    data={};audit={};outputs={}
    expected=json.loads((R/'setup/confirmation_eval.json').read_text());ids=[x['group_id'] for x in expected]
    assert len(set(ids))==128
    protocol={'backend':'vllm','compilation_mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','batch_invariant':True,'async_scheduling':False,'cap':2048}
    for t in TARGETS:
        rows={}
        for k in PRIMARY:
            paths=[R/path('confirmation',t,k,i) for i in range(4)] if k=='ar' else [R/path('confirmation',t,k)]
            ds=[json.loads(p.read_text()) for p in paths]
            assert all(d['complete'] and {z:d[z] for z in protocol}==protocol for d in ds)
            rr=[x for d in ds for x in d['rows']];by={x['group_id']:x for x in rr}
            assert len(rr)==len(by)==128 and set(by)==set(ids)
            rows[k]=[by[i] for i in ids]
        audit[t]={}
        for k in PRIMARY:
            bad=[i for i,x,y in zip(ids,rows[k],rows['ar']) if x['output_ids']!=y['output_ids'] or x['finish_reason']!=y['finish_reason']]
            audit[t][k]={'exact':128-len(bad),'disagreements':bad}
        outputs[t]=rows
    put(R/'results/confirmation_token_audit.json',audit)
    assert all(x['exact']==128 for d in audit.values() for x in d.values()),'Quarantine comparisons; exact-token mismatch'
    for t,rows in outputs.items():
        original=[x['seconds'] for x in rows['original']];ar=sum(x['seconds'] for x in rows['ar']);data[t]={}
        for k,rr in rows.items():
            secs=[x['seconds'] for x in rr];total=sum(secs)
            data[t][k]={'exact':128,'seconds':total,'tokens':sum(len(x['output_ids']) for x in rr),'speedup_vs_ar':ar/total,
                'speedup_vs_original':sum(original)/total,'paired_prompt_bootstrap95_vs_original':interval(original,secs),
                'acceptance':aggregate(rr) if k!='ar' else None}
            if k in ['fusion_r56','draft_r3']:
                train=json.loads((R/f'modules/full/{k}/summary.json').read_text())
                gain=(sum(original)-total)/128
                data[t][k]['training_only_break_even_requests']=train['training_gpu_hours']*3600/gain if gain>0 else None
    put(R/'results/confirmation.json',{'targets':data,'audit':audit,'notes':[
        '128 fresh prompts reserved before rank results; smallest parameter-matched pair predeclared',
        'Models trained only on adapted-target rollouts; base-target evaluation is a transfer diagnostic, not a matched base-trained causal control',
        'Bootstrap resamples prompts, not independent training or hardware repetitions',
        'Break-even uses training GPU-seconds only; existing data generation, feature capture, storage and startup costs additional',
        'Static merged single-request inference, not a multi-tenant serving demonstration']})
    for t,d in data.items():
        for k,v in d.items():print(t,k,json.dumps(v),flush=True)
if __name__=='__main__':main()
