"""Recapture three bounded 4B cases with their canonical historical backend."""
import subprocess,sys,time
from common import *

def main():
    execution_guard(preflight=True)
    import torch
    assert torch.cuda.device_count()==1
    node=os.environ['SLURMD_NODENAME'];source_node=sys.argv[1] if len(sys.argv)>1 else node
    assert source_node in ['node08','node09']
    sources=read(HERE/'validation'/f'canonical_capture_sources_{source_node}.json')
    state=dict(node=node,job_id=os.environ['SLURM_JOB_ID'],rows=[],complete=False)
    report=HERE/'validation'/f"canonical_capture_{state['job_id']}.json"
    for scope,source in sources.items():
        log=HERE/'validation/logs'/f"canonical_capture_{scope}_{state['job_id']}.log";start=time.time()
        with log.open('w') as out:
            result=subprocess.run([sys.executable,str(HERE/'collect_missing.py'),'--scope',scope,'--stage','capture',
                                   '--preflight','--reuse-preflight-rollouts',str(HERE/source)],stdout=out,stderr=subprocess.STDOUT)
        state['rows'].append(dict(scope=scope,returncode=result.returncode,seconds=time.time()-start,log=str(log)))
        write(report,state)
        if result.returncode:raise RuntimeError('Canonical capture failed; inspect preserved log')
    state['complete']=True;write(report,state)

if __name__=='__main__':main()
