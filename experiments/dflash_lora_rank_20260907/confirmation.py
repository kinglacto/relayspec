"""Bounded fresh-set diagnostics; full evaluation requires a separately audited gate."""
from launch_r4 import *
from common import *
PRIMARY=['ar','original','fusion_r56','draft_r3']
TARGETS=['base','adapted']
def path(tag,target,variant,part=None):
    side='ar' if variant=='ar' else 'native' if variant=='original' else 'mapped'
    return f'measurements/{tag}_{target}_full_{variant}/{side}'+('.json' if part is None else f'_part{part}.json')
def run(stage):
    if stage=='check':
        c=json.loads((R/'setup/confirmation_contract.json').read_text());assert c['evaluation_sha256']==sha(R/'setup/confirmation_eval.json')
        s.tasks([s.shell('confirm_check_'+t+'_'+k,f'python evaluate_confirmation.py --variant {k} --target {t} --output-tag confirmation_check --count 8',SAFE) for t in TARGETS for k in PRIMARY],minutes=15)
        ds=fetch_many([path('confirmation_check',t,k) for t in TARGETS for k in PRIMARY]);audit={}
        for t in TARGETS:
            ref=ds[path('confirmation_check',t,'ar')]['rows'];assert len(ref)==8
            for k in PRIMARY:
                rows=ds[path('confirmation_check',t,k)]['rows'];assert len(rows)==8
                bad=[x['group_id'] for x,y in zip(rows,ref) if x['group_id']!=y['group_id'] or x['output_ids']!=y['output_ids'] or x['finish_reason']!=y['finish_reason']]
                audit[t+'_'+k]={'exact':8-len(bad),'differences':bad}
        put(R/'validation/confirmation_tokens.json',audit)
        assert all(x['exact']==8 for x in audit.values())
    elif stage=='full':
        assert json.loads((R/'validation/confirmation_release.json').read_text())['passed']
        # Shard slow AR controls four ways; each specification remains one GPU/request.
        ar=[s.shell(f'confirmation_ar_{t}_{i}',f'python evaluate_confirmation.py --variant ar --target {t} --output-tag confirmation --count 128 --workers 4 --worker {i}',SAFE) for t in TARGETS for i in range(4)]
        s.tasks(ar,minutes=15)
        specs=[s.shell(f'confirmation_{t}_{k}',f'python evaluate_confirmation.py --variant {k} --target {t} --output-tag confirmation --count 128',SAFE) for t in TARGETS for k in PRIMARY if k!='ar']
        s.tasks(specs,minutes=15)
        fetch_many([path('confirmation',t,'ar',i) for t in TARGETS for i in range(4)]+[path('confirmation',t,k) for t in TARGETS for k in PRIMARY if k!='ar'])
    else:raise ValueError(stage)
if __name__=='__main__':run(sys.argv[1])
