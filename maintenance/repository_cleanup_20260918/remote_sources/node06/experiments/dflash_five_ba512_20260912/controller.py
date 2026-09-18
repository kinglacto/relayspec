"""Local controller: only recorded assistant jobs count toward the concurrency cap."""
from pathlib import Path
import subprocess,json,shlex,sys,time,math,fcntl,datetime,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];REMOTE=(HERE/'setup/execution_root.txt').read_text().strip() if (HERE/'setup/execution_root.txt').exists() else '/tmp/yashas.kotre/spec_decode/experiments/'+HERE.name
NODE=os.environ.get('SD_NODE', (HERE/'setup/execution_node.txt').read_text().strip() if (HERE/'setup/execution_node.txt').exists() else 'node06')
assert NODE in ['node06','node07','node12']
USER=(ROOT/'username').read_text().strip();ACCOUNT=(ROOT/'account').read_text().strip()
def ssh(cmd):return subprocess.check_output(['ssh','-o','ConnectTimeout=20','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2',USER+'@turing.iiit.ac.in',cmd],text=True,timeout=90)
def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def remote(script):
 # Small control scripts use argv; avoid unreliable nested SSH stdin forwarding.
 cmd='cd '+shlex.quote(REMOTE)+' && python3 -c '+shlex.quote(script)
 return ssh('ssh -o ConnectTimeout=20 '+NODE+' '+shlex.quote(cmd))

def reconcile():
 with (ROOT/'turing_budget.json').open('r+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);b=json.load(lock);ids=[x['slurm_job_id'] for x in b['active_reservations'] if x.get('slurm_job_id')]
  if not ids:return {}
  raw=ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={}
  for line in raw.splitlines():
   a=line.split('|')
   if a[0] in ids:states[a[0]]=(a[1],int(a[2]))
  terminal={'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','CANCELLED'}
  keep=[]
  for x in b['active_reservations']:
   state,secs=states.get(x.get('slurm_job_id'),('',0))
   if state.split()[0:1] and state.split()[0] in terminal:
    minutes=math.ceil(secs/60)*x['gpu_count'];cost=round(minutes/60,6)
    if not any(y['slurm_job_id']==x['slurm_job_id'] for y in b['usage_records']):
     b['usage_records'].append(dict(slurm_job_id=x['slurm_job_id'],status=state,elapsed_seconds=secs,gpu_count=x['gpu_count'],charged_gpu_minutes=minutes,charged_gpu_hours=cost,family=x.get('family')));b['used']=round(b['used']+cost,6)
   else:keep.append(x)
  b['active_reservations']=keep;b['reserved_active']=round(sum(x['gpu_hours'] for x in keep),6);b['remaining']=round(b['approved']-b['used']-b['reserved_active'],6)
  lock.seek(0);json.dump(b,lock,indent=2);lock.write('\n');lock.truncate();return states
def submit(stage, gpus=1, minutes=60):
 reconcile()
 with (ROOT/'turing_budget.json').open('r+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);b=json.load(lock)
  assert b['concurrency_policy']['max_concurrent_gpus']==4
  assert sum(x['gpu_count'] for x in b['active_reservations'])+gpus<=4,'Assistant active/pending reservations exceed cap'
  hours=minutes/60*gpus;assert b['remaining']>=hours
  reservation=dict(reservation_id=HERE.name+'-'+stage,gpu_count=gpus,gpu_hours=hours,max_runtime_seconds=minutes*60,family=HERE.name,status='reserved_before_submission')
  b['active_reservations'].append(reservation);b['reserved_active']=round(b['reserved_active']+hours,6);b['remaining']=round(b['remaining']-hours,6)
  def persist():lock.seek(0);json.dump(b,lock,indent=2);lock.write('\n');lock.truncate();lock.flush()
  persist()
  cmd=['sbatch','--parsable','--account='+ACCOUNT,'--partition=u22','--qos=high','--nodelist='+NODE,'--gres=gpu:'+str(gpus),'--cpus-per-task='+str(8*gpus),'--mem='+str(64*gpus)+'G','--time='+str(minutes),'--job-name=sd-length-'+stage,'--output='+REMOTE+'/setup/'+stage+'-%j.log','--wrap','exec timeout '+str(minutes*60-60)+' bash '+shlex.quote(REMOTE+'/setup/'+stage+'.sh')]
  try:jid=ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  except Exception:
   # Keep uncertain submissions reserved; do not silently risk a duplicate.
   reservation['status']='submission_uncertain';persist();raise
  reservation.update(slurm_job_id=jid,status='submitted');persist()
 jobs=json.loads((HERE/'setup/jobs.json').read_text()) if (HERE/'setup/jobs.json').exists() else []
 jobs.append(dict(stage=stage,slurm_job_id=jid,node=NODE,gpu_count=gpus,max_minutes=minutes));write(HERE/'setup/jobs.json',jobs)
 print('SUBMITTED',stage,jid,flush=True);return jid
def wait(ids):
 while True:
  states=reconcile()
  # Completed jobs may already have been reconciled by another check.
  raw=ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  bad={k:v for k,v in states.items() if v.split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED'}}
  if bad:raise RuntimeError(bad)
  if len(states)==len(ids) and all(v=='COMPLETED' for v in states.values()):return
  time.sleep(30)
def state(phase):write(HERE/'state.json',dict(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
if __name__=='__main__':
 if sys.argv[1]=='submit':submit(sys.argv[2])
 elif sys.argv[1]=='reconcile':print(reconcile())
 else:raise ValueError('Use sweep.py for orchestration')
