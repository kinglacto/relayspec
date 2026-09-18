"""Exact-token and protocol audit before comparing the matched-budget rank curve."""
from common import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
from launch_r2 import VARIANTS

def main():
    ar=json.loads((OLD/'measurements/full/ar.json').read_text())
    ref={r['group_id']:r for r in ar['rows']}
    arsec=sum(r['seconds'] for r in ar['rows'])
    controls=json.loads((PREV/'results/final.json').read_text())['variants']
    expected=dict(backend='vllm',compilation_mode=0,cudagraph_mode='FULL_DECODE_ONLY',
                  batch_invariant=True,async_scheduling=False,cap=2048)
    results={}
    for k in VARIANTS:
        p=R/f'measurements/full_{k}/mapped.json';d=json.loads(p.read_text())
        assert d['complete'] and len(d['rows'])==128
        assert {key:d[key] for key in expected}==expected
        rows=d['rows'];by={x['group_id']:x for x in rows};assert len(by)==128 and set(by)==set(ref)
        bad=[i for i in ref if by[i]['output_ids']!=ref[i]['output_ids'] or by[i]['finish_reason']!=ref[i]['finish_reason']]
        train=json.loads((R/f'modules/full/{k}/summary.json').read_text())
        sec=sum(x['seconds'] for x in rows)
        results[k]={'exact':128-len(bad),'disagreements':bad,'seconds':sec,
                    'tokens':sum(len(x['output_ids']) for x in rows),
                    'acceptance':aggregate(rows),'trainable_parameters':train['trainable_parameters'],
                    'training_seconds':train['training_seconds'],'training_gpu_hours':train['training_gpu_hours'],
                    'epoch_losses':[x['mean_batch_loss'] for x in train['history']],
                    'raw_path':str(p),'raw_sha256':sha(p),
                    'device_uuids':sorted({v['device_uuid'] for x in rows for v in x['device']})}
    put(R/'results/token_audit.json',results)
    assert all(x['exact']==128 for x in results.values()),'Token disagreement: quarantine comparison'
    for x in results.values():
        x.update(tokens_per_second=x['tokens']/x['seconds'],speedup_vs_original=controls['original']['seconds']/x['seconds'],
                 speedup_vs_ar=arsec/x['seconds'],speedup_vs_dense_ce_mapper=controls['token_mapper']['seconds']/x['seconds'])
    put(R/'results/final.json',{'variants':results,'reused_controls':controls,'ar_seconds':arsec,
         'notes':['One training seed; fixed final checkpoint; same cached data and token objective',
                  '128 previously inspected prompts: exploratory, not fresh confirmation',
                  'Static merged exports: no dynamic multi-adapter runtime claim',
                  'Historical controls used for initial screening; small timing gaps require repeated comparison']})
    for k,x in results.items():
        print(k,json.dumps({key:x[key] for key in ['exact','trainable_parameters','training_seconds','seconds','speedup_vs_original','acceptance']}),flush=True)

if __name__=='__main__':main()
