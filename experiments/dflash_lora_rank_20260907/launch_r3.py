"""Validate all new parameterizations before releasing matched-budget fits."""
import json,sys
import control as s
from common import R,OLD,PREV,put,sha
VARIANTS=['fusion_r56','draft_r3','fusion_r112','draft_r6','fusion_r224','draft_r12','fusion_full']
EXTRA=f'''export PYTHONPATH={s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1'''
SAFE=EXTRA+f'''
export PYTHONPATH={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:{s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_CACHE_ROOT={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT'''

def fetch_many(paths):
    j=s.access()
    try:
        raw=s.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({p:json.loads(Path(p).read_text()) for p in '+repr(paths)+'}))')
    finally:s.c.ssh('scancel '+j)
    result=json.loads(raw)
    for p,d in result.items():put(R/p,d)
    return result

def token_check(tag):
    ref={x['group_id']:x for x in json.loads((OLD/'measurements/full/ar.json').read_text())['rows']}
    loaded=fetch_many([f'measurements/{tag}_{k}/mapped.json' for k in VARIANTS])
    out={}
    for k in VARIANTS:
        d=loaded[f'measurements/{tag}_{k}/mapped.json'];assert d['complete'] and len(d['rows'])==8
        bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
        out[k]={'exact':8-len(bad),'total':8,'disagreements':bad}
    put(R/f'validation/{tag}_tokens.json',out)
    assert all(not x['disagreements'] for x in out.values()),'Preserve outputs; stop for investigation'
    print('EXACT8',out,flush=True)

def main(stage):
    if stage=='check':
        contract={'upstream_revision':'953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef',
          'parent':str(PREV),'variants':VARIANTS,'matched_pairs':[
              ['fusion_r56','draft_r3',860160],['fusion_r112','draft_r6',1720320],['fusion_r224','draft_r12',3440640]],
          'training':{'examples':4096,'response_cap':4096,'epochs':3,'anchors':8,'block':16,'loss':'unchanged upstream hard-token CE',
              'seed':42,'lr':1e-4,'alpha_over_rank':1,'dropout':0,'effective_batch':8,'optimizer':'AdamW','checkpoint':'final'},
          'eval':{'count':128,'cap':2048,'temperature':0,'thinking':False,'runtime':'same validated native vLLM as parent'},
          'deviations':['Existing parent task/data/runtime deviations apply','PEFT at fusion only versus all seven projections of each draft layer',
                        'Direct full-fusion control initialized from original fusion; all other parameters frozen'],
          'data_reuse':'Parent dense context and saved adapted-target tokens; no new decode or capture',
          'source_sha256':{p.name:sha(p) for p in R.glob('*.py')}}
        put(R/'setup/contract.json',contract)
        s.tasks([s.shell('check_r2_'+k,f'python check_r2.py --kind {k}\npython boundary.py --kind {k}',EXTRA) for k in VARIANTS],minutes=15)
        data=fetch_many([f'validation/{prefix}_{k}.json' for k in VARIANTS for prefix in ['check_r2','boundary']])
        assert all(d['passed'] for d in data.values())
        for f,d,n in contract['matched_pairs']:
            assert data[f'validation/check_r2_{f}.json']['variants'][f]['trainable_parameters']==n
            assert data[f'validation/check_r2_{d}.json']['variants'][d]['trainable_parameters']==n
        s.tasks([s.shell('ddp_check', 'torchrun --standalone --nproc_per_node=2 train.py --tag check_native --kind fusion_r56 --epochs 1 --max-steps 4',EXTRA)],gpus=2,minutes=15)
        fetch_many(['modules/check_native/fusion_r56/summary.json'])
        s.tasks([s.shell('export_check_r2_'+k,f'python evaluate.py --tag check_r2 --variant {k} --count 8 --workers 1',SAFE) for k in VARIANTS],minutes=15)
        token_check('check_r2');s.c.state('checks_passed_awaiting_manual_release')
    elif stage=='train':
        release=json.loads((R/'validation/release.json').read_text());assert release['passed']
        s.tasks([s.shell('train_'+k,f'torchrun --standalone --nproc_per_node=2 train.py --tag full --kind {k} --epochs 3',EXTRA) for k in VARIANTS],gpus=2,minutes=20)
        data=fetch_many([f'modules/full/{k}/summary.json' for k in VARIANTS])
        for k,x in data.items():print('TRAINED',k,{y:x[y] for y in ['optimizer_steps','training_seconds','trainable_parameters']},flush=True)
    elif stage=='eval':
        s.tasks([s.shell('full_export_'+k,f'python evaluate_r2.py --tag full --output-tag full_check --variant {k} --count 8 --workers 1',SAFE) for k in VARIANTS],minutes=15)
        token_check('full_check')
        s.tasks([s.shell('eval_'+k,f'python evaluate_r2.py --tag full --variant {k} --count 128 --workers 1',SAFE) for k in VARIANTS],minutes=15)
        fetch_many([f'measurements/full_{k}/mapped.json' for k in VARIANTS])
    else:raise ValueError(stage)

if __name__=='__main__':main(sys.argv[1])
