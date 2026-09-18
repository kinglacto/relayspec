"""Trace each ORIGINAL serving disagreement at its first divergent token.
Exact replay after that point is not required to examine the first divergence,
but both histories and emitted tokens through that point must be reproduced.
No automated approval: missing/nonreproduced cases remain explicitly unresolved.
"""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def load(folder):
    out={}
    for p in (ROOT/'results').glob(f'node*/dflash_mse100_20260914/{folder}/*.json'):
        d=json.loads(p.read_text())
        if not d.get('complete'):continue
        key=d['method'],d['clients'];assert key not in out
        out[key]={x['id']:x for x in d['rows']}
    return out

def main():
    original=load('validation_serving');replay=load('diagnostic_serving');events=[]
    for (method,clients),rows in sorted(original.items()):
        if method=='ar' or ('ar',clients) not in original:continue
        ar=original['ar',clients]
        assert rows.keys()==ar.keys()
        for identity,spec in rows.items():
            a,b=ar[identity]['output_ids'],spec['output_ids']
            if a==b:continue
            pos=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
            e={'method':method,'clients':clients,'id':identity,'first_mismatch':pos,
               'ar_token':a[pos] if pos<len(a) else None,'spec_token':b[pos] if pos<len(b) else None,
               'reproduced_through_divergence':False,'ar_selected_is_max':None,'spec_selected_is_max':None,
               'ar_margin':None,'spec_margin':None,'status':'replay pending'}
            ra=replay.get(('ar',clients),{}).get(identity)
            rb=replay.get((method,clients),{}).get(identity)
            if ra is not None and rb is not None:
                reproduced=pos<min(len(a),len(b)) and ra['output_ids'][:pos+1]==a[:pos+1] and rb['output_ids'][:pos+1]==b[:pos+1]
                e['reproduced_through_divergence']=reproduced
                e['status']='original first divergence not reproduced'
                if reproduced:
                    for label,x,token in [('ar',ra,a[pos]),('spec',rb,b[pos])]:
                        assert len(x['output_ids'])==len(x['logprobs'])
                        probs=x['logprobs'][pos];assert str(token) in probs
                        ranked=sorted((v['logprob'] for v in probs.values()),reverse=True)
                        e[label+'_selected_is_max']=abs(probs[str(token)]['logprob']-ranked[0])<1e-6
                        e[label+'_margin']=ranked[0]-ranked[1]
                    e['status']='reproduced; target-logprob manual review required'
            events.append(e)
    counts={status:sum(e['status']==status for e in events) for status in sorted({e['status'] for e in events})}
    out=ROOT/'validation';out.mkdir(exist_ok=True)
    result={'full_serving_approved':False,'original_disagreements':len(events),'status_counts':counts,'events':events,
            'note':'Only top-10 target logprobs are captured. Matching through the original first divergence permits inspecting that event; it does not by itself approve full serving or certify every later token. Length-only differences need a separate stopping-contract review.'}
    (out/'original_serving_divergences.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'original_serving_divergences.csv').open('w',newline='') as f:
        if events:
            w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
    print(json.dumps(counts))
if __name__=='__main__':main()
