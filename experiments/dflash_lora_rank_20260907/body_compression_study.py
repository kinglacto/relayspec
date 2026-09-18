"""A compressed body-LoRA control for the compact fusion result."""
from launch_r4 import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate

def run():
    s.tasks([s.shell('compress_body','python compress_body.py',EXTRA)],minutes=10)
    d=fetch_many(['validation/body_compression.json','modules/full/draft_svd1_from_r3/summary.json']);assert d['validation/body_compression.json']['passed']
    refs=[]
    for i in range(4):refs+=json.loads((R/f'measurements/confirmation_adapted_full_ar/ar_part{i}.json').read_text())['rows']
    ref={x['group_id']:x for x in refs};expected=[x['group_id'] for x in json.loads((R/'setup/confirmation_eval.json').read_text())]
    measured=None
    for tag,count in [('body_compression_check',8),('body_compression_full',128)]:
        s.tasks([s.shell(tag,f'python evaluate_confirmation.py --model-tag full --variant draft_svd1_from_r3 --target adapted --output-tag {tag} --count {count}',SAFE)],minutes=15)
        p=f'measurements/{tag}_adapted_full_draft_svd1_from_r3/mapped.json';x=fetch_many([p])[p]
        assert x['complete'] and [r['group_id'] for r in x['rows']]==expected[:count]
        bad=[r['group_id'] for r in x['rows'] if r['output_ids']!=ref[r['group_id']]['output_ids'] or r['finish_reason']!=ref[r['group_id']]['finish_reason']]
        put(R/f'validation/{tag}.json',{'exact':count-len(bad),'differences':bad});assert not bad
        measured=x['rows']
    control=json.loads((R/'results/confirmation.json').read_text())['targets']['adapted']['original'];seconds=sum(x['seconds'] for x in measured)
    result={'exact':128,'seconds':seconds,'speedup_vs_original':control['seconds']/seconds,'acceptance':aggregate(measured),
       'compression':d['modules/full/draft_svd1_from_r3/summary.json'],'note':'Post-training compression, not rank1 training from scratch; one seed; selected after compact-fusion results on the same confirmation set.'}
    put(R/'results/body_compression.json',result);print(json.dumps({k:result[k] for k in ['exact','seconds','speedup_vs_original','acceptance']}),flush=True)
if __name__=='__main__':run()
