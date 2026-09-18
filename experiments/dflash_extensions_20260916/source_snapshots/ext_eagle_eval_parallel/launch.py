"""Local budgeted submission: reserve before sbatch; retain receipt and ownership."""
import argparse,fcntl,json,subprocess,shlex,datetime,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--gpus',type=int,required=True);p.add_argument('--minutes',type=int,required=True);p.add_argument('--dependency');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args();assert 0<a.gpus<=8
host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in';remote='/scratch/node08/yashas.kotre/spec_decode';rel=str(HERE.relative_to(ROOT))
subprocess.run(['ssh',host,'mkdir -p '+shlex.quote(remote+'/'+rel+'/logs')],check=True)
snapshot=HERE/'source_snapshots'/a.name;snapshot.mkdir(parents=True,exist_ok=False)
for source in HERE.iterdir():
 if source.is_file() and source.suffix in ['.py','.sh','.json','.md']:shutil.copy2(source,snapshot/source.name)
files=[str(x) for x in HERE.iterdir() if x.is_file() and x.suffix in ['.py','.sh','.json','.md']]
subprocess.run(['scp','-q',*files,host+':'+remote+'/'+rel+'/'],check=True)
with open(ROOT/'turing_budget.json.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);bp=ROOT/'turing_budget.json';b=json.loads(bp.read_text());reserve=a.gpus*a.minutes/60
 assert b['remaining']>=reserve,(b['remaining'],reserve)
 if a.dependency:
  predecessor_gpus=sum(x['gpu_count'] for x in b['active_reservations'] if x.get('slurm_job_id') in a.dependency.split(':'))
  assert predecessor_gpus>=a.gpus,'Dependent stage must release at least its GPU count'
 else:assert sum(x['gpu_count'] for x in b['active_reservations'])+a.gpus<=8
 assert not any(x['key']==a.name for x in b['active_reservations'])
 entry=dict(key=a.name,gpu_count=a.gpus,gpu_hours=reserve,node='node08',status='reserved');b['active_reservations'].append(entry);b['reserved_active']+=reserve;b['remaining']-=reserve;bp.write_text(json.dumps(b,indent=2)+'\n')
 cmd=['sbatch','--parsable','--account=priyesh.shukla','--partition=u22','--qos=high','--nodelist=node08',f'--gres=gpu:{a.gpus}','--cpus-per-task=8','--mem=64G',f'--time={a.minutes}',f'--job-name={a.name}','--chdir=/tmp/yashas.kotre/spec_decode',f'--output=/tmp/yashas.kotre/spec_decode/{rel}/logs/%j.out',f'{remote}/{rel}/worker.sh',*a.args]
 if a.dependency:cmd.insert(1,'--dependency=afterok:'+a.dependency)
 try:job=subprocess.check_output(['ssh',host,shlex.join(cmd)],text=True).strip().split(';')[0];assert job.isdigit()
 except Exception:
  b['active_reservations'].remove(entry);b['reserved_active']-=reserve;b['remaining']+=reserve;bp.write_text(json.dumps(b,indent=2)+'\n');raise
 entry.update(status='submitted',slurm_job_id=job);bp.write_text(json.dumps(b,indent=2)+'\n')
 receipt=dict(job_id=job,name=a.name,gpus=a.gpus,minutes=a.minutes,args=a.args,dependency=a.dependency,submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(HERE/(a.name+'_launch.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
