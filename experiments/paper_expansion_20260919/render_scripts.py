"""Generate detached Slurm script FILES only. This module never calls sbatch/srun."""
import shlex
from common import *
from matrix import matrix

def render(name,command,gpus=1,minutes=60):
    script=f'''#!/bin/bash
#SBATCH --job-name=expand-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={8*gpus}
#SBATCH --mem={64*gpus}G
#SBATCH --time={minutes}
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
# The Python execution guard also refuses to run while the user pause is in force.
exec timeout --signal=TERM {max(60,minutes*60-60)} "$PY" {shlex.join(command)}
'''
    path=HERE/'scripts'/(name+'.sbatch');path.parent.mkdir(exist_ok=True);path.write_text(script)

def main():
    m=matrix();write(HERE/'matrix.json',m)
    relative='experiments/'+HERE.name
    for scope in ['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca','T1','T2','T4']:
        for stage in ['generate','capture']:
            args=[f'{relative}/collect_missing.py','--scope',scope,'--stage',stage]
            render(f'collection_{scope}_{stage}_preflight',args+['--preflight'],1,20)
            render(f'collection_{scope}_{stage}',args,1,240)
    for fit in m['fits']:
        manifest=f"{relative}/manifests/"+(f"{fit['size']}_{fit['domain']}_subset{fit['subset_seed']}.json" if fit['family']=='lora' else f"{fit['pair']}_subset{fit['subset_seed']}.json")
        # LoRA manifests use a size prefix, preventing 4B/8B math collisions.
        args=[f'{relative}/fit_lora.py','--manifest',manifest,'--size',fit['size'],'--kind',fit['kind']] if fit['family']=='lora' else [f'{relative}/fit_cross.py','--manifest',manifest]
        command=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']+args
        render(fit['id']+'_preflight',command+['--preflight'],2,20)
        render(fit['id'],command,2,60)
    for pair in ['T1','T2','T4']:
        args=[f'{relative}/regression.py','--manifest',f'{relative}/manifests/{pair}_canonical.json']
        render(pair+'_regression_preflight',args+['--preflight'],1,20)
        render(pair+'_regression',args,1,120)
    fits={f['id']:f for f in m['fits']}
    for e in m['evaluations']:
        if e['stage']=='E5':
            args=[f'{relative}/vllm_long.py','--config',f"{relative}/resolved/{e['id']}.json"]
        else:
            args=[f'{relative}/evaluate.py','--method','mapped','--temperature',str(e['temperature'])]
            if 'pair' in e:
                args+=['--pair',e['pair'],'--task',e['workload']]
                if e['stage']=='E4' and 'subset42' in e['fit']:
                    checkpoint='experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit/export/overrides.safetensors'
                else:checkpoint=f"{relative}/fits/{e['fit']}/export/overrides.safetensors"
            else:
                f=fits[e['fit']];args+=['--size',f['size'],'--domain',f['domain']]
                checkpoint=f"{relative}/fits/{e['fit']}/export/model.safetensors"
            args+=['--checkpoint',checkpoint]
            if e['stage']=='E4':args+=['--profile-bridge']
        render(e['id']+'_preflight',args+['--preflight'],1,30)
        render(e['id'],args,1,180 if e['stage']=='E5' else 90)
        if e['stage']=='E4':
            trace=args+['--trace-only','--trace-prompts','8']
            render(e['id']+'_trace_preflight',trace+['--preflight'],1,30)
            render(e['id']+'_trace',trace,1,60)
    print('Wrote 578 Slurm script files, including collection and separate bounded bridge trace passes. No submission performed; paused execution guard remains active.')

if __name__=='__main__':main()
