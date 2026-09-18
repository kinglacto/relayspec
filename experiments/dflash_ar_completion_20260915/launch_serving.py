"""Reserve and submit AR-only optimized serving; full jobs held for manual preflight review."""
from pathlib import Path
import json,subprocess,shlex,fcntl
R=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
u=(R/'username').read_text().strip();host=u+'@turing.iiit.ac.in'
def ssh(s):return subprocess.check_output(['ssh',host,s],text=True).strip()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
assert not (H/'serving_launch.json').exists()
with (R/'turing_budget.json.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);b=json.loads((R/'turing_budget.json').read_text())
 for r in list(b['active_reservations']):
  jid=r['slurm_job_id'];out=ssh('sacct -X -n -P -j '+jid+' -o JobID,State,ElapsedRaw').splitlines()
  row=next(x.split('|') for x in out if x.split('|')[0]==jid)
  assert row[1]=='COMPLETED',row
  sec=int(row[2]);hours=sec*r['gpu_count']/3600
  b['used']+=hours;b['reserved_active']-=r['gpu_hours'];b['active_reservations'].remove(r)
  b['usage_records'].append(dict(slurm_job_id=jid,status=row[1],gpu_count=r['gpu_count'],elapsed_seconds=sec,charged_gpu_hours=hours))
 b['remaining']=b['approved']-b['used']-b['reserved_active'];save(R/'turing_budget.json',b)
 assert b['remaining']>=4.5,b['remaining']
 jobs=[];save(H/'serving_launch.json',jobs)
 for pair,node,mins in [('T1','node08',90),('T2','node08',40),('T3','node09',40),('T4','node09',40)]:
  for stage,m in [('preflight',15),('full',mins)]:
   remote=f'/scratch/{node}/{u}/spec_decode/experiments/{H.name}'
   script=f'serving_preflight_{pair}.sh' if stage=='preflight' else f'serving_{pair}.sh'
   ssh('mkdir -p '+remote+'/logs')
   subprocess.run(['scp',str(H/script),host+':'+remote+'/'+script],check=True,stdout=subprocess.DEVNULL)
   hours=m/60;key=f'ar_serving_{pair}_{stage}'
   r=dict(key=key,gpu_count=1,gpu_hours=hours,node=node,status='reserved')
   b['active_reservations'].append(r);b['reserved_active']+=hours;b['remaining']-=hours;save(R/'turing_budget.json',b)
   cmd=['sbatch','--parsable','--partition=u22','--account=priyesh.shukla','--qos=high','--nodelist='+node,'--gres=gpu:1','--cpus-per-task=6','--mem=64G','--time='+str(m),'--job-name=ar-serve-'+pair+'-'+stage,'--output='+remote+'/logs/'+pair+'-'+stage+'-%j.log','--chdir=/tmp/'+u+'/spec_decode']
   if stage=='full':cmd+=['--hold']
   cmd+=['--wrap','bash /tmp/'+u+'/spec_decode/experiments/'+H.name+'/'+script]
   jid=ssh(shlex.join(cmd)).split(';')[0];assert jid.isdigit();r.update(slurm_job_id=jid,status='held' if stage=='full' else 'submitted');save(R/'turing_budget.json',b)
   jobs.append(dict(pair=pair,stage=stage,node=node,job_id=jid,minutes=m));save(H/'serving_launch.json',jobs)
 print(json.dumps(jobs,indent=2))
