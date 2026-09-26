"""CPU-only job matrix. No submission API and no implicit control reruns."""
from common import *

PLACEMENTS = ['maps_full','fusion_delta','body_r128','joint_auf','maps_r128']
LORAS = [('4b',d) for d in ['math','kicad','nanocoder']] + [('8b',d) for d in ['math','codealpaca']]
PAIRS = ['T1','T2','T4']
TASKS = ['math','gsm','code','chat']

def matrix(source_inventory=None):
    if source_inventory is None and (HERE/'source_pool_inventory.json').exists():
        source_inventory=read(HERE/'source_pool_inventory.json')
    pools={r['scope']:r for r in (source_inventory or {}).get('scopes',[])}
    skipped=[]
    def eligible(scope,n):
        if scope not in pools:
            return True  # Unresolved specifications remain paused; not released for fitting.
        if pools[scope]['eligible_unique']<=n:
            if scope not in skipped:skipped.append(scope)
            return False
        return True
    fits, evaluations = [], []
    for seed in [43,44]:
        for size,domain in LORAS:
            if not eligible(f'{size}_{domain}',4096):continue
            for kind in PLACEMENTS if size=='4b' else ['maps_full']:
                fit_id = size+'_'+identity(domain,seed,kind)
                fits.append(dict(id=fit_id, stage='E2',family='lora',size=size,domain=domain,
                                 kind=kind,subset_seed=seed,examples=4096,epochs=1,lr=1e-4,
                                 init_seed=42,anchors=32,gpus=2,status='not_launched',
                                 prerequisites=['audited selected-ID pool','finite-gradient/export preflight']))
                for temp in ([0,1] if kind=='maps_full' else [0]):
                    evaluations.append(dict(stage='E2',fit=fit_id,workload=domain,temperature=temp,
                                            engine='transformers',cap=2048,method='mapped'))
        for pair in PAIRS:
            if not eligible('cross_shared',16384):continue
            fit_id=f'{pair}_subset{seed}_fivew'
            fits.append(dict(id=fit_id,stage='E2',family='cross',pair=pair,kind='fivew',
                             subset_seed=seed,examples=16384,epochs=3,lr=.001,
                             coverage=.25,segment='prompt_response',init_seed=42,gpus=2,
                             status='not_launched',prerequisites=['larger eligible pool and cache','fit preflight']))
            for task in TASKS:
                for temp in [0,1]:
                    evaluations.append(dict(stage='E2',fit=fit_id,workload=task,temperature=temp,
                                            engine='transformers',cap=2048,method='mapped',
                                            pair=pair,needs_sampler_reconciliation=pair=='T4' and temp==1))
    if not skipped:assert len(fits)==40 and len(evaluations)==92
    solves=[dict(stage='E3',pair=p,objective='record-balanced relative feature MSE only',
                 fits=1,gpus=1,status='not_launched') for p in PAIRS]
    for pair in PAIRS:
        for task in TASKS:
            evaluations.append(dict(stage='E3',pair=pair,fit=pair+'_weighted_ls',workload=task,
                                    temperature=0,engine='transformers',cap=2048,method='mapped'))
    for seed in [42,43,44]:
        if seed!=42 and not any(f['id']==f'T4_subset{seed}_fivew' for f in fits):continue
        for task in TASKS:
            evaluations.append(dict(stage='E4',pair='T4',fit=f'T4_subset{seed}_fivew',
                                    workload=task,temperature=0,engine='transformers',cap=2048,
                                    method='mapped',profile_bridge=True))
    scopes=[dict(size=s,domain=d,workload=d) for s,d in LORAS]
    scopes += [dict(pair=p,workload=t) for p in PAIRS for t in TASKS]
    for scope in scopes:
        for cap in [8192,16384]:
            for method in ['ar','native','mapped']:
                evaluations.append(dict(stage='E5',**scope,method=method,temperature=0,
                                        cap=cap,engine='vllm',clients=1,checkpoint='canonical_original'))
    if not skipped:assert len(evaluations)==218
    for i,e in enumerate(evaluations):
        e.update(id=f"{e['stage']}_eval_{i:03d}",status='not_launched',
                 reuse_policy='Exact contract match only; completed compatible cells never rerun')
    return dict(status='PAUSED_BY_USER_NO_JOBS',fits=fits,solves=solves,evaluations=evaluations,
                skipped_subset_scopes=skipped,
                data_policy='Repeat only if eligible source pool > fit size; overlaps allowed, identical selected sets forbidden',
                completed_excluded=['Original-checkpoint Table 1 temperature evaluation (per user)'],
                confirmation=dict(status='scope not finalized; no jobs or fixed count'),
                launch_authorized=False)

if __name__=='__main__':
    write(HERE/'matrix.json',matrix())
    print('Prepared 40 fit specifications, 3 solves, 218 evaluation specifications. No jobs submitted.')
