"""Bounded E5 validity checks, one allocated GPU; reuse identical engines."""
import subprocess,sys,signal,time,traceback
from common import *

def main():
    execution_guard(preflight=True)
    node=os.environ['SLURMD_NODENAME'];assert node in ['node08','node09']
    import torch
    assert torch.cuda.device_count()==1
    if not (HERE/'cache_inventory'/f'{node}_summary.json').exists():
        subprocess.run([sys.executable,str(HERE/'inventory_selected_cache.py'),'--node',node],check=True)
    subprocess.run([sys.executable,str(HERE/'prepare_e5.py'),'--node',node],check=True)
    inventory=read(HERE/'validation'/f'e5_config_inventory_{node}.json')
    groups={}
    for row in inventory['rows']:
        if row['status']!='resolved_not_gpu_released':continue
        path=HERE/'resolved'/f"{row['id']}.json";c=read(path)
        key=digest(dict(engine=c['engine_args'],lora=c['lora'],environment=c['environment']))
        groups.setdefault(key,[]).append(path)
    report=HERE/'validation'/f"e5_campaign_{os.environ['SLURM_JOB_ID']}.json"
    state=dict(node=node,job_id=os.environ['SLURM_JOB_ID'],groups=[],deferred=[r for r in inventory['rows'] if r['status']!='resolved_not_gpu_released'],complete=False)
    write(report,state)
    for key,paths in groups.items():
        start=time.time();log=HERE/'validation/logs'/f"e5_{os.environ['SLURM_JOB_ID']}_{key[:12]}.log"
        command=[sys.executable,str(HERE/'vllm_long.py'),'--config',*map(str,paths),'--preflight']
        print('START',','.join(p.stem for p in paths),flush=True)
        with log.open('w') as out:
            proc=subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=1500)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                code=124
        state['groups'].append(dict(cells=[p.stem for p in paths],exit_code=code,seconds=time.time()-start,log=str(log),status='process_ok_pending_audit' if code==0 else 'failed'))
        write(report,state);print('END',key[:12],code,flush=True)
        # A shared-engine defect must be diagnosed before trying other groups.
        if code:break
    state['complete']=len(state['groups'])==len(groups);write(report,state)

if __name__=='__main__':main()
