"""One predeclared rank-56 post-training compression control."""
from launch_r4 import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate

def run():
    s.tasks([s.shell('truncate_fusion','python truncate.py',EXTRA)],minutes=10)
    d=fetch_many(['validation/truncate.json','modules/full/fusion_svd56/summary.json']);assert d['validation/truncate.json']['passed']
    s.tasks([s.shell('truncate_check','python evaluate_r2.py --tag full --output-tag svd_check --variant fusion_svd56 --count 8 --workers 1',SAFE)],minutes=15)
    path='measurements/svd_check_fusion_svd56/mapped.json';x=fetch_many([path])[path]
    ref={r['group_id']:r for r in json.loads((OLD/'measurements/full/ar.json').read_text())['rows']}
    bad=[r['group_id'] for r in x['rows'] if r['output_ids']!=ref[r['group_id']]['output_ids'] or r['finish_reason']!=ref[r['group_id']]['finish_reason']]
    put(R/'validation/svd_tokens.json',{'rows':len(x['rows']),'differences':bad})
    assert x['complete'] and len(x['rows'])==8 and not bad
    s.tasks([s.shell('truncate_eval','python evaluate_r2.py --tag full --output-tag svd_full --variant fusion_svd56 --count 128 --workers 1',SAFE)],minutes=15)
    path='measurements/svd_full_fusion_svd56/mapped.json';x=fetch_many([path])[path]
    bad=[r['group_id'] for r in x['rows'] if r['output_ids']!=ref[r['group_id']]['output_ids'] or r['finish_reason']!=ref[r['group_id']]['finish_reason']]
    put(R/'results/svd_token_audit.json',{'rows':len(x['rows']),'differences':bad})
    assert x['complete'] and len(x['rows'])==len({r['group_id'] for r in x['rows']})==128 and not bad
    full=json.loads((R/'results/final.json').read_text());seconds=sum(r['seconds'] for r in x['rows'])
    put(R/'results/svd.json',{'exact':128,'seconds':seconds,'acceptance':aggregate(x['rows']),
        'speedup_vs_original':full['reused_controls']['original']['seconds']/seconds,
        'compression':d['modules/full/fusion_svd56/summary.json'],
        'full_fusion_training_gpu_hours':full['variants']['fusion_full']['training_gpu_hours'],
        'limitation':'Post-training compression uses a full-parameter fit first; not a training-budget-matched competitor.'})
if __name__=='__main__':run()
