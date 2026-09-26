"""Approved timing extension. Keeps historical E5 IDs/configs unchanged."""
from common import *
from matrix import matrix,LORAS,PAIRS,TASKS

def canonical_checkpoint(scope):
    if scope.get('pair'):
        pair=scope['pair']
        return ('experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors'
                if pair=='T1' else f'experiments/dflash_phase2_remaining_20260915/artifacts/{pair}/fit/export/overrides.safetensors')
    if scope['size']=='8b':
        return read(ROOT/'experiments/dflash_ready_20260913/setup/qwen8b.json')['mapper_exports'][scope['domain']]
    return f"experiments/dflash_auf32_20260912/exports/{scope['domain']}_maps_full/maps_full/model.safetensors"

def reference_key(scope,temp):
    return f"{scope.get('pair',scope.get('size','')+'_'+scope.get('domain',''))}_{scope['workload']}_t{temp}_c2048"

def timing_matrix():
    base=matrix();fits={f['id']:f for f in base['fits']};jobs=[];refs=[]
    scopes=[dict(size=s,domain=d,workload=d) for s,d in LORAS]
    scopes += [dict(pair=p,workload=t) for p in PAIRS for t in TASKS]
    for scope in scopes:
        for temp in [0,1]:
            key=reference_key(scope,temp)
            refs.append(dict(id=key,scope=scope,temperature=temp,
                historical_pass=0,new_passes=[1,2],reuse_across_all_training_subsets=True,
                historical_import='Requires audited exact-contract historical pass; never fabricate or replace it silently'))
            for repeat in [1,2]:
                jobs.append(dict(id=f"repeat_{key}_native_p{repeat}",stage='NATIVE_PRECURSOR',
                    **scope,temperature=temp,cap=2048,engine='transformers',method='native',
                    timing_pass=repeat,reference_group=key,checkpoint=None))
    for e in base['evaluations']:
        f=fits.get(e.get('fit'));headline=e['stage']=='E3' or (e['stage']=='E2' and f['kind'] in ['maps_full','fivew'])
        passes=range(3) if headline else [0]
        for repeat in passes:
            job=dict(e,timing_pass=repeat,id=e['id'] if repeat==0 else e['id']+f'_p{repeat}')
            if f and f['family']=='lora':job.update(size=f['size'],domain=f['domain'])
            if e['stage']!='E5':job['reference_group']=reference_key(job,e['temperature'])
            if e['stage']=='E4':job['timing_role']='instrumented diagnostic only; use E2/original uninstrumented timings for headline speed'
            jobs.append(job)
    order=[]
    for repeat in [1,2]:
        wave=sorted(j['id'] for j in jobs if j['stage']=='NATIVE_PRECURSOR' and j['timing_pass']==repeat)
        order+=wave if repeat==1 else wave[::-1]
    for repeat in [0,1,2]:
        wave=sorted(j['id'] for j in jobs if j['stage'] not in ['NATIVE_PRECURSOR','E4','E5'] and j['timing_pass']==repeat)
        if repeat==1:wave=wave[::-1]
        if repeat==2:wave=wave[len(wave)//2:]+wave[:len(wave)//2]
        order+=wave
    order += [j['id'] for j in jobs if j['stage'] in ['E4','E5']]
    assert len(order)==len(set(order))==len(jobs)
    return dict(fits=base['fits'],solves=base['solves'],references=refs,evaluations=jobs,planned_launch_order=order,
        stage_order=['Audit/import compatible historical native pass 0',
                     'Run native passes 1 and 2 once per reference group',
                     'Freeze shared native three-pass mean; run mapped timing passes',
                     'Separate bridge diagnostics and one-pass vLLM long output'],
        full_launch_authorized=False,long_vllm_passes=1,
        cached_first_seed_passes=1,cached_first_seed_additional_passes=0,
        cached_first_seed_rule='Reuse cached first-seed values unchanged in every table; no added mapper timing passes or inferred timing SD',
        native_rule='Two added passes + one compatible historical pass; average run-level mean-request TPS; same denominator for every subset',
        ar_rule='Existing compatible AR reference retained; do not claim three-pass AR uncertainty',
        placement_rule='One pass initially; close comparisons need a separately scoped repeat before superiority claims')

if __name__=='__main__':
    m=timing_matrix();write(HERE/'timing_matrix.json',m)
    print(len(m['evaluations']),'evaluation passes;',len(m['references']),'shared native groups; no jobs submitted')
