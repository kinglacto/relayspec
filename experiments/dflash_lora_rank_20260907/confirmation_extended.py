"""Fresh primary comparison plus spectrum-motivated secondary compression rows."""
from confirmation import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
EXTRAS=['fusion_svd2_from_r56','full_mapper','fusion_svd1_from_r56','fusion_tail_after2']

def run_extended():
    assert json.loads((R/'validation/confirmation_release.json').read_text())['passed']
    assert json.loads((R/'results/compression.json').read_text())['variants']['fusion_svd2_from_r56']['exact']==128
    put(R/'setup/confirmation_secondary_contract.json',{'extra_rows':EXTRAS,'target':'adapted','selection':'Rank2 was chosen from training-update spectrum, then checked on original exploratory128. Rank1 and removal of top2 are secondary controls declared before fresh full-set evaluation; no fresh full-set results used to select ranks. Earlier full mapper is a reference for retained latency reduction.','checkpoint':'fixed source final checkpoint, no fresh-set tuning'})
    s.tasks([s.shell('tiny_spectrum_controls','python compress_single.py --rank 1\npython compress_single.py --rank 2 --tail',EXTRA)],minutes=10)
    validations=fetch_many(['validation/compress_full_fusion_svd1_from_r56.json','validation/compress_full_fusion_tail_after2.json','modules/full/fusion_svd1_from_r56/summary.json','modules/full/fusion_tail_after2/summary.json'])
    assert all(v['passed'] for k,v in validations.items() if k.startswith('validation/'))
    s.tasks([s.shell('confirm_extra_check_'+k,f'python evaluate_confirmation.py --variant {k} --target adapted --output-tag confirmation_extra_check --count 8',SAFE) for k in EXTRAS],minutes=15)
    ds=fetch_many([path('confirmation_extra_check','adapted',k) for k in EXTRAS]);ref=json.loads((R/path('confirmation_check','adapted','ar')).read_text())['rows'];audit={}
    for k in EXTRAS:
        d=ds[path('confirmation_extra_check','adapted',k)];assert d['complete'] and len(d['rows'])==8
        bad=[x['group_id'] for x,y in zip(d['rows'],ref) if x['group_id']!=y['group_id'] or x['output_ids']!=y['output_ids'] or x['finish_reason']!=y['finish_reason']]
        audit[k]={'exact':8-len(bad),'differences':bad}
    put(R/'validation/confirmation_extra_tokens.json',audit);assert all(v['exact']==8 for v in audit.values())
    ar=[s.shell(f'confirmation_ar_{t}_{i}',f'python evaluate_confirmation.py --variant ar --target {t} --output-tag confirmation --count 128 --workers 4 --worker {i}',SAFE) for t in TARGETS for i in range(4)]
    s.tasks(ar,minutes=15)
    configs=[(t,k) for t in TARGETS for k in PRIMARY if k!='ar']+[('adapted',k) for k in EXTRAS]
    specs=[s.shell(f'confirmation_{t}_{k}',f'python evaluate_confirmation.py --variant {k} --target {t} --output-tag confirmation --count 128',SAFE) for t,k in configs]
    s.tasks(specs,minutes=15)
    fetch_many([path('confirmation',t,'ar',i) for t in TARGETS for i in range(4)]+[path('confirmation',t,k) for t,k in configs])
    import report_confirmation as report
    report.main();primary=json.loads((R/'results/confirmation.json').read_text())['targets']['adapted']
    refs=[]
    for i in range(4):refs+=json.loads((R/path('confirmation','adapted','ar',i)).read_text())['rows']
    by={x['group_id']:x for x in refs};ids=[x['group_id'] for x in json.loads((R/'setup/confirmation_eval.json').read_text())]
    orig_by={x['group_id']:x for x in json.loads((R/path('confirmation','adapted','original')).read_text())['rows']}
    out={}
    for k in EXTRAS:
        d=json.loads((R/path('confirmation','adapted',k)).read_text());rows=d['rows'];assert d['complete'] and [x['group_id'] for x in rows]==ids
        bad=[x['group_id'] for x in rows if x['output_ids']!=by[x['group_id']]['output_ids'] or x['finish_reason']!=by[x['group_id']]['finish_reason']]
        seconds=sum(x['seconds'] for x in rows)
        out[k]={'exact':128-len(bad),'differences':bad,'seconds':seconds,'acceptance':aggregate(rows),
          'speedup_vs_original':primary['original']['seconds']/seconds,
          'paired_prompt_bootstrap95_vs_original':report.interval([orig_by[i]['seconds'] for i in ids],[x['seconds'] for x in rows])}
    put(R/'results/confirmation_compression.json',out);assert all(v['exact']==128 for v in out.values())
    for k,v in out.items():print(k,json.dumps(v),flush=True)
if __name__=='__main__':run_extended()
