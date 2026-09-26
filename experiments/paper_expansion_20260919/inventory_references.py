"""Read-only index of historical controls. Inventory is not a reuse release.

Do not fabricate missing sampler/asset contracts or regenerate completed runs.
"""
from common import *

def inspect(scope, method, pattern, task=None):
    files=sorted(ROOT.glob(pattern)); rows=[]; metadata=[]
    for path in files:
        d=read(path)
        if isinstance(d,list):
            rr=[r for r in d if task is None or r.get('task')==task]
            meta=dict(complete=None,cap=None,temperature=None)
        else:
            rr=d.get('methods',{}).get(method,d.get('rows',[]))
            if task is not None and any('task' in r for r in rr):
                rr=[r for r in rr if r.get('task')==task]
            meta={k:d.get(k) for k in ['complete','cap','temperature','top_p','top_k','dtype','attention_backend','node','fingerprint']}
        rows+=rr
        metadata.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),rows=len(rr),saved_contract=meta))
    ids=[r.get('id',r.get('group_id')) for r in rows]
    return dict(scope=scope,method=method,files=metadata,rows=len(rows),
                unique_ids=len(set(ids)),all_ids_present=all(x is not None for x in ids),
                positive_timings=bool(rows) and all(r.get('seconds',0)>0 for r in rows),
                status='candidate_needs_contract_reconciliation' if rows else 'not_located',
                reuse_authorized=False)

def main():
    out=[];base='experiments/dflash_transformers_20260912/measurements/'
    for domain in ['math','nanocoder','kicad']:
        for method in ['ar','native']:
            stem=(f'{domain}_bfloat16_full_rerun_baselines_part*.json' if domain!='kicad'
                  else f'kicad_bfloat16_full_{method}_cap2048_part*.json')
            out.append(inspect('4b_'+domain,method,base+stem))
    for domain in ['math','codealpaca']:
        for method in ['ar','native']:
            out.append(inspect('8b_'+domain,method,
                f'experiments/dflash_ready_20260913/measurements/{domain}_bfloat16_full_l40s_qwen8b_{method}_part*.json'))
    for pair in ['T1','T2','T4']:
        for task in ['math','gsm','code','chat']:
            for method in ['ar','native']:
                if pair=='T1':pattern=f'experiments/dflash_phase2_20260913/measurements/T1_{method}_{task}_part*.json'
                elif method=='native':pattern=f'experiments/dflash_phase2_remaining_20260915/artifacts/{pair}/standalone/native_{task}.json'
                elif pair=='T2':pattern=f'experiments/dflash_ar_completion_20260915/measurements/T2_ar_{task}_part*.json'
                else:pattern='experiments/dflash_phase2_20260913/t4/measurements/ar.json'
                out.append(inspect(pair+'_'+task,method,pattern,task if pair=='T4' and method=='ar' else None))
    write(HERE/'validation/reference_inventory.json',dict(
        controls=out,expected_controls=34,found_cohorts=sum(x['rows']==128 and x['unique_ids']==128 for x in out),
        completed_E1=dict(user_reports_complete=True,rerun_allowed=False,
            status='Original sampled-result artifacts and sampler provenance not reconciled; dependency deferred'),
        missing_original_placement_contract=dict(scope='4B KiCad',required_cap=2048,
            known_old_cap=8192,variants=['fusion_delta','body_r128','joint_auf','maps_r128'],
            action='Locate matching original-cap artifacts before deciding whether any missing-cap evaluation is needed; do not rerun completed matches'),
        qualification='A file/ID/timing inventory, not approval to combine historical and new timings. Reconcile exact prompts, hardware, target/adapter revisions and RNG contract before ratios. Unknown metadata stays unknown.',
        full_launch_authorized=False))
    print('Historical controls:',sum(x['rows']==128 and x['unique_ids']==128 for x in out),'of 34 located')

if __name__=='__main__':main()
