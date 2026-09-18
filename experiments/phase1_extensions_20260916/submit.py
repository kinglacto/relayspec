import argparse,json,fcntl,subprocess,shlex,datetime
from pathlib import Path
E=Path(__file__).resolve().parent;ROOT=E.parents[1];rel=str(E.relative_to(ROOT));host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
p=argparse.ArgumentParser();p.add_argument('--node',required=True);p.add_argument('--name',required=True);p.add_argument('--gpus',type=int,required=True);p.add_argument('--minutes',type=int,required=True);p.add_argument('--dependency');p.add_argument('--preflight',action='store_true');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
base=f'/scratch/{a.node}/yashas.kotre/spec_decode';subprocess.run(['ssh',host,shlex.join(['mkdir','-p',f'{base}/{rel}/logs'])],check=True)
subprocess.run(['scp','-q',*[str(x) for x in E.iterdir() if x.is_file() and x.suffix in ['.py','.sh','.json','.md']],f'{host}:{base}/{rel}/'],check=True)
with open(ROOT/'turing_budget.json.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);bp=ROOT/'turing_budget.json';b=json.loads(bp.read_text());charge=a.gpus*a.minutes/60;assert b['remaining']>=charge,(b['remaining'],charge)
 assert not any(x['key']==a.name for x in b['active_reservations'])
 cmd=['sbatch','--parsable','--account=priyesh.shukla','--partition=u22','--qos=high',f'--nodelist={a.node}',f'--gres=gpu:{a.gpus}','--cpus-per-task=8','--mem=96G',f'--time={a.minutes}',f'--job-name={a.name}','--chdir=/tmp/yashas.kotre/spec_decode',f'--output=/tmp/yashas.kotre/spec_decode/{rel}/logs/%j.out']
 if a.dependency:cmd+=['--dependency=afterok:'+a.dependency]
 cmd += [f'{base}/{rel}/'+('preflight_worker.sh' if a.preflight else 'worker.sh'),*a.args]
 job=subprocess.check_output(['ssh',host,shlex.join(cmd)],text=True).strip().split(';')[0];assert job.isdigit()
 entry=dict(key=a.name,gpu_count=a.gpus,gpu_hours=charge,node=a.node,status='submitted',slurm_job_id=job);b['active_reservations'].append(entry);b['reserved_active']+=charge;b['remaining']-=charge;bp.write_text(json.dumps(b,indent=2)+'\n')
 receipt=dict(job_id=job,node=a.node,gpus=a.gpus,minutes=a.minutes,args=a.args,dependency=a.dependency,preflight=a.preflight,utc=datetime.datetime.now(datetime.timezone.utc).isoformat());f=E/'launches.json';rows=json.loads(f.read_text()) if f.exists() else [];rows.append(receipt);f.write_text(json.dumps(rows,indent=2)+'\n');print(receipt)
