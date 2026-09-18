"""Compare instrumented serving replays with originals; no automatic approvals."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    results=[];diagnostics={}
    for node in ('node08','node09'):
        directory=ROOT/'results'/node/'dflash_mse100_20260914/diagnostic_serving'
        for p in directory.glob('*.json'):
            d=json.loads(p.read_text());diagnostics[d['method'],d['clients']]=d
            assert d['preflight'] and (d.get('diagnostic_only') or d['client_sha256']=='b3049f1c36805e512ddce842a0081aa4d5e6446f535a6e2f1c69062cf0431b0e'), 'Unrecognized diagnostic provenance'
            originals=list((ROOT/'results').glob(f"node*/dflash_mse100_20260914/validation_serving/{p.name}"))
            assert len(originals)==1
            old=json.loads(originals[0].read_text());refs={r['id']:r for r in old['rows']}
            assert set(refs)=={r['id'] for r in d['rows']}
            for row in d['rows']:
                assert len(row['logprobs'])==len(row['output_ids']), 'Token/logprob alignment failure'
                original=refs[row['id']]['output_ids']
                failures=[]
                margins=[]
                for i,(token,probs) in enumerate(zip(row['output_ids'],row['logprobs'])):
                    assert str(token) in probs
                    ordered=sorted(((int(k),v['logprob']) for k,v in probs.items()),key=lambda x:x[1],reverse=True)
                    if probs[str(token)]['logprob'] < ordered[0][1]-1e-6: failures.append(i)
                    margins.append(ordered[0][1]-ordered[1][1] if len(ordered)>1 else None)
                results.append({'method':d['method'],'clients':d['clients'],'id':row['id'],
                                'reproduced_original_output':original==row['output_ids'],
                                'non_argmax_positions':failures,'top_two_logprob_margins':margins,
                                'review_status':'needs matched AR/spec first-divergence review'})
    comparisons=[]
    for (method,clients),d in diagnostics.items():
        if method=='ar' or ('ar',clients) not in diagnostics:continue
        refs={row['id']:row for row in diagnostics['ar',clients]['rows']}
        for row in d['rows']:
            ar=refs[row['id']]
            pos=next((i for i,(a,b) in enumerate(zip(ar['output_ids'],row['output_ids'])) if a!=b),None)
            if pos is None:continue
            pair={'method':method,'clients':clients,'id':row['id'],'first_mismatch':pos,'status':'manual review required; does not waive original mismatch'}
            for label,x in [('ar',ar),('spec',row)]:
                ranked=sorted(x['logprobs'][pos].items(),key=lambda kv:kv[1]['logprob'],reverse=True)
                pair[label]={'token':x['output_ids'][pos],'top_logprobs':ranked[:3],
                             'margin':ranked[0][1]['logprob']-ranked[1][1]['logprob']}
                original=next(item for item in results if item['method']==('ar' if label=='ar' else method) and item['clients']==clients and item['id']==row['id'])
                pair[label]['reproduces_original']=original['reproduced_original_output']
            comparisons.append(pair)
    out=ROOT/'validation/serving_logprob_review.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'full_serving_approved':False,'provenance_note':'Initial diagnostic client v1 omitted diagnostic_only and recorded the underlying server hash. Recognized solely by its pinned client SHA and diagnostic directory; raw outputs preserved. Subsequent clients record diagnostic wrapper hash explicitly.','rows':results,'first_divergences':comparisons},indent=2)+'\n')
    print(len(results),'diagnostic sequences;',sum(r['reproduced_original_output'] for r in results),'exact reproductions')
if __name__=='__main__':main()
