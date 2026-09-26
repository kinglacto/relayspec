"""Representative GPU checks after moving preprocessing outside the timer."""
import subprocess,sys
from common import *
from timing_matrix import canonical_checkpoint

execution_guard(preflight=True)
records=[]
for scope,method,temp,repeat in [('4b_math','native',0,1),('4b_math','native',0,2),('4b_math','mapped',1,1),('T1','mapped',0,1)]:
    args=[sys.executable,str(HERE/'evaluate.py'),'--method',method,'--temperature',str(temp),'--timing-pass',str(repeat),'--preflight','--timing-smoke',
          '--preflight-case',str(HERE/'validation/timing_cases'/f'{scope}_{method}.json')]
    case=dict(pair='T1') if scope=='T1' else dict(size='4b',domain='math')
    args+=['--pair','T1','--task','math'] if scope=='T1' else ['--size','4b','--domain','math']
    if method=='mapped':args+=['--checkpoint',canonical_checkpoint(case)]
    log=HERE/'validation/logs'/f"timer_boundary_{os.environ['SLURM_JOB_ID']}_{scope}_{method}_{temp}_{repeat}.log"
    with log.open('w') as out:r=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT)
    records.append(dict(scope=scope,method=method,temperature=temp,timing_pass=repeat,returncode=r.returncode,log=str(log)))
    write(HERE/'validation'/f"timer_boundary_{os.environ['SLURM_JOB_ID']}.json",dict(rows=records,complete=False))
    assert r.returncode==0,str(log)
    print(scope,method,temp,repeat,'passed',flush=True)
write(HERE/'validation'/f"timer_boundary_{os.environ['SLURM_JOB_ID']}.json",dict(rows=records,complete=True,full_release=False))
