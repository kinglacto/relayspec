"""Replicate the predeclared smallest pair across two additional training seeds."""
from launch_r4 import *
from common import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
TRAIN_PAIRS=[(seed,k) for seed in [43,44] for k in ['fusion_r56','draft_r3']]
PAIRS=[(seed,k) for seed in [43,44] for k in ['fusion_r56','draft_r3','fusion_svd2_from_r56']]
def rawpath(tag,seed,k):return f'measurements/{tag}_adapted_seed{seed}_{k}/mapped.json'
def audit(tag,count):
    refs=[]
    for i in range(4):refs+=json.loads((R/f'measurements/confirmation_adapted_full_ar/ar_part{i}.json').read_text())['rows']
    ref={x['group_id']:x for x in refs};expected=[x['group_id'] for x in json.loads((R/'setup/confirmation_eval.json').read_text())[:count]]
    ds=fetch_many([rawpath(tag,seed,k) for seed,k in PAIRS]);out={}
    for seed,k in PAIRS:
        d=ds[rawpath(tag,seed,k)];rows=d['rows'];assert d['complete'] and [x['group_id'] for x in rows]==expected
        bad=[x['group_id'] for x in rows if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
        out[f'{seed}_{k}']={'exact':count-len(bad),'differences':bad}
    put(R/f'validation/{tag}_tokens.json',out);assert all(x['exact']==count for x in out.values())
    return ds

def run():
    put(R/'setup/repeat_contract.json',{'seeds':[42,43,44],'pair':['fusion_r56','draft_r3'],'data_order':'Fixed across seeds; initialization and training anchor randomness vary','checkpoint':'final','evaluation':'same reserved confirmation128; no checkpoint or seed selection'})
    s.tasks([s.shell(f'train_seed{seed}_{k}',f'torchrun --standalone --nproc_per_node=2 train_r2.py --tag full --output-tag seed{seed} --kind {k} --seed {seed} --epochs 3',EXTRA) for seed,k in TRAIN_PAIRS],gpus=2,minutes=20)
    fetch_many([f'modules/seed{seed}/{k}/summary.json' for seed,k in TRAIN_PAIRS])
    s.tasks([s.shell(f'compress_seed{seed}',f'python compress_single.py --tag seed{seed} --rank 2',EXTRA) for seed in [43,44]],minutes=10)
    validations=fetch_many([f'validation/compress_seed{seed}_fusion_svd2_from_r56.json' for seed in [43,44]]+[f'modules/seed{seed}/fusion_svd2_from_r56/summary.json' for seed in [43,44]])
    assert all(v['passed'] for p,v in validations.items() if p.startswith('validation/'))
    s.tasks([s.shell(f'repeat_check_{seed}_{k}',f'python evaluate_confirmation.py --model-tag seed{seed} --variant {k} --target adapted --output-tag repeat_check --count 8',SAFE) for seed,k in PAIRS],minutes=15)
    audit('repeat_check',8)
    s.tasks([s.shell(f'repeat_eval_{seed}_{k}',f'python evaluate_confirmation.py --model-tag seed{seed} --variant {k} --target adapted --output-tag repeat_full --count 128',SAFE) for seed,k in PAIRS],minutes=15)
    ds=audit('repeat_full',128);control=json.loads((R/'results/confirmation.json').read_text())['targets']['adapted']['original'];out={}
    for seed,k in PAIRS:
        rows=ds[rawpath('repeat_full',seed,k)]['rows'];seconds=sum(x['seconds'] for x in rows)
        out[f'{seed}_{k}']={'seed':seed,'variant':k,'seconds':seconds,'acceptance':aggregate(rows),'speedup_vs_original':control['seconds']/seconds,
                           'training':json.loads((R/f"modules/seed{seed}/{'fusion_r56' if k=='fusion_svd2_from_r56' else k}/summary.json").read_text()),'exact':128}
    put(R/'results/repeats.json',{'variants':out,'seed42_source':['results/confirmation.json','results/confirmation_compression.json'],'control_note':'Fresh-set original drafter control reused; this tests training randomness, not independent hardware repetitions.'})
    for k,v in out.items():print(k,v['seconds'],v['acceptance']['mean_acceptance_length'],v['speedup_vs_original'],flush=True)
if __name__=='__main__':run()
