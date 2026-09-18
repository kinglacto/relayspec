import json,fcntl,subprocess,shlex,sys
from pathlib import Path
E=Path(__file__).resolve().parent;ROOT=E.parents[2];rel=str(E.relative_to(ROOT));host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
def ssh(args):return subprocess.check_output(['ssh',host,shlex.join(args)],text=True).strip()
receipts=[]
for node in ['node09','node07']:
 base=f'/scratch/{node}/yashas.kotre/spec_decode';ssh(['mkdir','-p',f'{base}/{rel}/logs'])
 subprocess.run(['scp','-q',*[str(p) for p in E.iterdir() if p.suffix in ['.py','.sh','.json']],f'{host}:{base}/{rel}/'],check=True)
 for filename in ['dflash_benchmark.py']:
  subprocess.run(['scp','-q',str(E.parent/filename),f'{host}:{base}/experiments/dflash_ready_20260913/'],check=True)
for w in range(8):
 node='node09' if w<4 else 'node07';prior=None
 for stage,minutes in [('initial',90),('remaining',180)]:
  name=f'kicad_probe_resume_{stage}_{w}'
  with open(ROOT/'turing_budget.json.lock','a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'turing_budget.json';b=json.loads(p.read_text());charge=minutes/60;assert b['remaining']>=charge
   assert not any(x['key']==name for x in b['active_reservations'])
   cmd=['sbatch','--parsable','--account=priyesh.shukla','--partition=u22','--qos=high',f'--nodelist={node}','--gres=gpu:1','--cpus-per-task=6','--mem=64G',f'--time={minutes}',f'--job-name={name}','--chdir=/tmp/yashas.kotre/spec_decode',f'--output=/tmp/yashas.kotre/spec_decode/{rel}/logs/%j.out']
   if prior:cmd+=['--dependency=afterok:'+prior]
   cmd+=[f'/scratch/{node}/yashas.kotre/spec_decode/{rel}/worker.sh',str(w),stage]
   jid=ssh(cmd).split(';')[0];assert jid.isdigit();b['active_reservations'].append(dict(key=name,slurm_job_id=jid,gpu_count=1,gpu_hours=charge,node=node,status='submitted'));b['reserved_active']+=charge;b['remaining']-=charge;p.write_text(json.dumps(b,indent=2)+'\n')
   receipts.append(dict(job_id=jid,node=node,worker=w,stage=stage,dependency=prior,minutes=minutes));(E/'launches.json').write_text(json.dumps(receipts,indent=2));print(receipts[-1],flush=True);prior=jid
