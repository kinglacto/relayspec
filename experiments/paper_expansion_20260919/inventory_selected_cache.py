"""CPU metadata inventory; candidates are not automatically compatible features.

Do not change source-selected cohorts to fit cache coverage. No generation,
CUDA allocation, training, or launch is performed by this command.
"""
import argparse
from common import *

def inventory(node):
    import torch
    torch.set_num_threads(2)
    scopes=(['4b_math','4b_nanocoder','8b_math','8b_codealpaca','T1','T2']
            if node=='node08' else ['4b_kicad','T4'])
    results=[]
    for scope in scopes:
        cross=scope.startswith('T')
        name='cross_shared' if cross else scope
        subsets={seed:read(HERE/'prompt_data'/f'{name}_subset{seed}.json') for seed in (43,44)}
        wanted={r['group_id'] for s in subsets.values() for r in s['rows']}
        if scope=='T1':folder=ROOT/'experiments/dflash_mse50_20260914/cache/prompt_response/T1'
        elif cross:folder=ROOT/'experiments/dflash_phase2_remaining_20260915/artifacts'/scope/'features'
        elif scope.startswith('8b_'):folder=ROOT/'experiments/dflash_qwen8b_20260913/features'/scope[3:]
        else:folder=ROOT/'experiments/dflash_decay32_20260912/features'/scope[3:]
        files=sorted(folder.glob('*_target.pt' if cross and scope!='T1' else '*.pt'))
        candidates={};errors=[]
        for path in files:
            try:
                data=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
                if cross:
                    rid=data.get('id')
                    if rid not in wanted:continue
                    if scope=='T1':
                        if data.get('fraction') not in [.25,.5] or data.get('segment')!='prompt_response':continue
                        item=dict(id=rid,paired_path=str(path))
                    else:
                        source=path.with_name(path.name.replace('_target.pt','_source.pt'))
                        if not source.is_file():continue
                        item=dict(id=rid,target_path=str(path),source_path=str(source),fraction=.25,segment='prompt_response')
                    candidates.setdefault(rid,[]).append(item)
                else:
                    for i,row in enumerate(data['rows']):
                        rid=row['group_id']
                        if rid not in wanted:continue
                        prompt=row['prompt_token_ids'];full=row['full_ids'];length=min(len(full),len(prompt)+4096)
                        assert full[:len(prompt)]==prompt
                        assert data['features'][i].shape[0]==len(full)
                        assert data['features'][i].shape[1]==(20480 if scope.startswith('8b_') else 12800)
                        if length<=len(prompt)+1:continue
                        candidates.setdefault(rid,[]).append(dict(id=rid,path=str(path),row=i,length=length,
                            prompt_hash=digest(prompt),length_available=len(full)-len(prompt)))
            except (OSError,KeyError,AssertionError,RuntimeError) as exc:
                errors.append(dict(path=str(path),error=repr(exc)))
        for seed,selection in subsets.items():
            ids=[r['group_id'] for r in selection['rows']]
            missing=[rid for rid in ids if rid not in candidates]
            result=dict(scope=scope,seed=seed,selection_contract=selection['contract'],
                selected_count=len(ids),candidate_count=len(ids)-len(missing),missing_count=len(missing),
                missing_ids=missing,candidates={rid:candidates[rid] for rid in ids if rid in candidates},
                scanned_files=len(files),errors=errors,
                training_ready=False,qualification='ID/shape candidates only; target, tokenizer, prompt and generation provenance must be audited before reuse')
            write(HERE/'cache_inventory'/f'{scope}_subset{seed}.json',result)
            results.append({k:v for k,v in result.items() if k not in ['candidates','missing_ids','errors']})
            print(scope,seed,result['candidate_count'],'candidate',len(missing),'missing',flush=True)
    write(HERE/'cache_inventory'/f'{node}_summary.json',dict(node=node,results=results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--node',choices=['node08','node09'],required=True)
    inventory(p.parse_args().node)
