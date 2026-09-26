"""Independent bounded audit of actual preflight exports; never releases a full fit.

Reconstruct folded projections from saved trainable parameters, check frozen
weights exactly, and distinguish FP32 composition from BF16 export rounding.
"""
import argparse, traceback
from common import *

def check_weight(got, expected):
    import torch
    expected=expected.to(dtype=torch.bfloat16,device='cpu')
    assert got.shape==expected.shape and got.dtype==torch.bfloat16
    assert torch.isfinite(got).all() and torch.isfinite(expected).all()
    delta=(got.float()-expected.float()).abs()
    fraction=float((got!=expected).float().mean())
    # Same FP32 composition and BF16 cast as export should match exactly.
    assert torch.equal(got,expected),dict(mismatch_fraction=fraction,max_error=float(delta.max()))
    return dict(exact_bf16_weight_match=True,mismatch_fraction=fraction)

def lora(folder):
    import torch
    from safetensors.torch import load_file
    name=folder.name;summary=read(folder/'summary.json')
    assert summary['complete'] and summary['preflight'] and summary['updates']==2
    assert summary['finite_gradients'] and summary['frozen_parameters_unchanged']
    state=torch.load(folder/'resume.pt',weights_only=False,map_location='cpu',mmap=True)
    assert state['contract']==summary['contract'] and state['step']==2
    params=state['parameters'];manifest=state['subset_manifest'];size=manifest['size']
    saved=read(HERE/'prompt_data'/f"{size}_{manifest['domain']}_subset{manifest['subset_seed']}.json")
    assert manifest['selected_prompt_contract']==saved['contract']
    assert {r['id'] for r in manifest['items']} <= {r['group_id'] for r in saved['rows']}
    src=ROOT/'model_staging'/f'dflash_qwen3_{size}'/'draft'
    base=load_file(str(src/'model.safetensors'));export=load_file(str(folder/'export/model.safetensors'))
    assert base.keys()==export.keys()
    assert read(src/'config.json')==read(folder/'export/config.json')
    kind=name.split('_subset',1)[1].split('_',1)[1];fc=base['fc.weight'].float().cuda()
    changed={'fc.weight'};checks=[]
    if kind.startswith('maps_'):
        pieces=[]
        for i,f in enumerate(fc.chunk(5,1)):
            a=params[f'fc.A.{i}'].float().cuda()
            w=params[f'fc.B.{i}'].float().cuda()@a if kind=='maps_r128' else a
            pieces.append(f@w)
        expected=torch.cat(pieces,1)
        checks.append(check_weight(export['fc.weight'],expected))
    elif kind=='fusion_delta':
        expected=fc+params['fc.delta'].float().cuda()
        checks.append(check_weight(export['fc.weight'],expected))
    elif kind=='joint_auf':
        expected=fc@params['fc.W'].float().cuda()
        checks.append(check_weight(export['fc.weight'],expected))
    elif kind=='body_r128':
        changed=set()
        for key,a in params.items():
            if '.lora_A.default.weight' not in key:continue
            mod=key.split('.lora_A.default.weight')[0]
            b=params[mod+'.lora_B.default.weight'];target=mod+'.weight'
            assert a.shape[0]==b.shape[1]==128
            expected=base[target].float().cuda()+2*(b.float().cuda()@a.float().cuda())
            checks.append(check_weight(export[target],expected));changed.add(target)
        assert len(changed)==35 and len(params)==70
    else:raise ValueError(kind)
    frozen=[k for k in base if k not in changed]
    assert all(torch.equal(base[k],export[k]) for k in frozen)
    assert all(torch.isfinite(v).all() for v in params.values())
    return dict(passed=True,run=name,contract=summary['contract'],kind=kind,
                frozen_export_tensors_exact=len(frozen),trained_export_tensors=len(changed),
                checks=checks,selected_question_membership=True,updates=2)

def cross(folder):
    import torch
    from safetensors.torch import load_file
    summary=read(folder/'summary.json');assert summary['complete'] and summary['preflight']
    c=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f"{folder.name.split('_')[0]}.json")
    interface=torch.load(folder/'interface.pt',weights_only=True,map_location='cpu',mmap=True)
    base=load_file(str(resolve(c['source_draft'])/'model.safetensors'))['fc.weight']
    assert torch.equal(interface['fusion'],base.to(interface['fusion'].dtype))
    expected=torch.cat([f.cuda()@w.cuda() for f,w in zip(interface['fusion'].chunk(5,1),interface['maps'])],1)
    export=load_file(str(folder/'export/overrides.safetensors'));assert set(export)=={'fc.weight'}
    result=check_weight(export['fc.weight'],expected)
    if 'weighted_ls' in folder.name:
        assert len(summary['diagnostics'])==5
        assert all(0<r['rank']<=r['dimension'] for r in summary['diagnostics'])
    else:assert summary['updates']==2
    return dict(passed=True,run=folder.name,contract=summary['contract'],frozen_fusion_exact=True,**result)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only');a=parser.parse_args()
    execution_guard(preflight=True)
    import torch
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    rows=[]
    for folder in sorted((HERE/'preflight').iterdir()):
        if not (folder/'summary.json').exists():continue
        if a.only and folder.name not in a.only.split(','):continue
        try:row=lora(folder) if folder.name.startswith(('4b_','8b_')) else cross(folder)
        except Exception:row=dict(run=folder.name,passed=False,error=traceback.format_exc())
        rows.append(row);torch.cuda.empty_cache();print(folder.name,row['passed'],flush=True)
        write(HERE/'validation'/f"export_audit_{os.environ['SLURM_JOB_ID']}.json",
              dict(job_id=os.environ['SLURM_JOB_ID'],rows=rows,passed=all(r['passed'] for r in rows),
                   scope='preflight artifacts only; does not release full dataset or full execution'))
    assert rows and all(r['passed'] for r in rows),'Some preflight export audits failed'

if __name__=='__main__':main()
