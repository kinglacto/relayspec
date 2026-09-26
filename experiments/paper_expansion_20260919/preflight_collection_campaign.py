"""One GPU, bounded missing-record generation and teacher capture only."""
import subprocess,sys,time
from common import *

def main():
    execution_guard(preflight=True)
    import torch
    assert torch.cuda.device_count()==1
    node=os.environ['SLURMD_NODENAME'];assert node in ['node08','node09']
    scopes=['4b_math','4b_nanocoder','8b_math','8b_codealpaca','T1','T2'] if node=='node08' else ['4b_kicad','T4']
    state=dict(node=node,job_id=os.environ['SLURM_JOB_ID'],rows=[],complete=False)
    report=HERE/'validation'/f"collection_campaign_{state['job_id']}.json"
    # Logging/resume code changed after the earlier family checks. Exercise it
    # on one native speculative engine per target width, not full evaluation.
    cell='E5_eval_135' if node=='node08' else 'E5_eval_117'
    log=HERE/'validation/logs'/f"counter_persistence_{state['job_id']}.log"
    with log.open('w') as out:
        checked=subprocess.run([sys.executable,str(HERE/'vllm_long.py'),'--config',str(HERE/'resolved'/f'{cell}.json'),'--preflight'],stdout=out,stderr=subprocess.STDOUT)
    state['rows'].append(dict(stage='serving_counter_persistence',cell=cell,exit_code=checked.returncode,log=str(log),status='pending_manual_audit' if checked.returncode==0 else 'failed'))
    write(report,state)
    if checked.returncode:return
    from collect_missing import setup
    for scope in scopes:
        case,_,_=setup(scope)
        target=resolve(case['target'])/'config.json'
        if not target.is_file():
            state['rows'].append(dict(scope=scope,status='deferred_missing_target',path=str(target)));write(report,state);continue
        for stage in ['generate','capture']:
            start=time.time();log=HERE/'validation/logs'/f"collection_{scope}_{stage}_{state['job_id']}.log"
            print('START',scope,stage,flush=True)
            with log.open('w') as out:
                process=subprocess.run([sys.executable,str(HERE/'collect_missing.py'),'--scope',scope,'--stage',stage,'--preflight'],stdout=out,stderr=subprocess.STDOUT)
            state['rows'].append(dict(scope=scope,stage=stage,exit_code=process.returncode,seconds=time.time()-start,log=str(log),status='pending_manual_audit' if process.returncode==0 else 'failed'))
            write(report,state);print('END',scope,stage,process.returncode,flush=True)
            if process.returncode:return
    state['complete']=True;write(report,state)

if __name__=='__main__':main()
