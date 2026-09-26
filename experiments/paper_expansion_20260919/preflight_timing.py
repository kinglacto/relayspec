"""Bounded checks of the revised timing runner; never a 128-prompt run."""
import subprocess,sys,time
from common import *
from timing_matrix import canonical_checkpoint

def main():
    execution_guard(preflight=True)
    import torch
    assert torch.cuda.device_count()==1
    node=os.environ['SLURMD_NODENAME']
    scope_node=os.environ.get('EXPANSION_TIMING_SCOPE_NODE',node)
    scopes=([dict(size='4b',domain='kicad')] if scope_node=='node09' else
        [dict(size='4b',domain=d) for d in ['math','nanocoder']]+[dict(size='8b',domain=d) for d in ['math','codealpaca']]+[dict(pair=p,workload='math') for p in ['T1','T2']])
    state=dict(job_id=os.environ['SLURM_JOB_ID'],node=node,complete=False,rows=[],full_run=False)
    report=HERE/'validation'/f"timing_preflight_{state['job_id']}.json"
    for scope in scopes:
        name=scope.get('pair',scope.get('size','')+'_'+scope.get('domain',''))
        for temp in [0,1]:
            for method in ['native','mapped']:
                repetitions=[1,2] if name=='4b_math' and method=='native' and temp==0 else [1]
                for repeat in repetitions:
                    args=[sys.executable,str(HERE/'evaluate.py'),'--method',method,'--temperature',str(temp),
                        '--timing-pass',str(repeat),'--preflight','--timing-smoke']
                    if scope.get('pair'):args+=['--pair',scope['pair'],'--task','math']
                    else:args+=['--size',scope['size'],'--domain',scope['domain']]
                    if method=='mapped':args+=['--checkpoint',canonical_checkpoint(scope)]
                    relocated=HERE/'validation/timing_cases'/f'{name}_{method}.json'
                    if scope_node!=node:args+=['--preflight-case',str(relocated)]
                    log=HERE/'validation/logs'/f"timing_{state['job_id']}_{name}_{method}_t{temp}_p{repeat}.log"
                    log.parent.mkdir(exist_ok=True);start=time.time()
                    with log.open('w') as out:r=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT)
                    state['rows'].append(dict(scope=name,method=method,temperature=temp,timing_pass=repeat,returncode=r.returncode,seconds=time.time()-start,log=str(log)))
                    write(report,state)
                    print(name,method,temp,repeat,r.returncode,flush=True)
                    if r.returncode:raise RuntimeError('Preflight discrepancy; inspect retained log, no full release')
    state['complete']=True;write(report,state)

if __name__=='__main__':main()
