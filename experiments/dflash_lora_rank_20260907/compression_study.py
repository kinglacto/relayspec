"""Exact-token checks and measured acceptance for spectrum-based compression."""
from launch_r4 import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
KS=['fusion_svd56','fusion_svd2_from_r56','fusion_svd4_from_r56','fusion_svd56_from_mapper']
def audit(tag,count):
    ref={x['group_id']:x for x in json.loads((OLD/'measurements/full/ar.json').read_text())['rows']}
    expected=[x['group_id'] for x in json.loads((OLD/'setup/math_eval.json').read_text())[:count]]
    ds=fetch_many([f'measurements/{tag}_{k}/mapped.json' for k in KS]);out={}
    for k in KS:
        d=ds[f'measurements/{tag}_{k}/mapped.json'];assert d['complete'] and [x['group_id'] for x in d['rows']]==expected
        bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
        out[k]={'exact':count-len(bad),'differences':bad}
    put(R/f'validation/{tag}_tokens.json',out);assert all(x['exact']==count for x in out.values())
    return ds

def run():
    s.tasks([s.shell('truncate_fusion','python truncate.py',EXTRA),s.shell('compression_more','python compress_more.py',EXTRA)],minutes=10)
    d=fetch_many(['validation/truncate.json','validation/compression_more.json','results/compression_factors.json']+[f'modules/full/{k}/summary.json' for k in KS])
    assert d['validation/truncate.json']['passed'] and d['validation/compression_more.json']['passed']
    s.tasks([s.shell('compression_check_'+k,f'python evaluate_r2.py --tag full --output-tag compression_check --variant {k} --count 8 --workers 1',SAFE) for k in KS],minutes=15)
    audit('compression_check',8)
    s.tasks([s.shell('compression_eval_'+k,f'python evaluate_r2.py --tag full --output-tag compression_full --variant {k} --count 128 --workers 1',SAFE) for k in KS],minutes=15)
    ds=audit('compression_full',128);control=json.loads((R/'results/final.json').read_text())['reused_controls']['original'];out={}
    for k in KS:
        rows=ds[f'measurements/compression_full_{k}/mapped.json']['rows'];seconds=sum(x['seconds'] for x in rows)
        out[k]={'exact':128,'seconds':seconds,'acceptance':aggregate(rows),'speedup_vs_original':control['seconds']/seconds,'compression':d[f'modules/full/{k}/summary.json']}
    put(R/'results/compression.json',{'variants':out,'note':'Exploratory interventions selected from the observed spectra. Compression preserves the full source training cost. Historical control timings reused.'})
    for k,v in out.items():print(k,v['seconds'],v['acceptance']['mean_acceptance_length'],v['speedup_vs_original'],flush=True)
if __name__=='__main__':run()
