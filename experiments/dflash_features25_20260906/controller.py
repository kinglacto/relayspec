"""Local controller: only recorded assistant jobs count toward the concurrency cap."""
from pathlib import Path
import subprocess,json,shlex,sys,time,math,fcntl,datetime
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];REMOTE='/tmp/yashas.kotre/spec_decode/experiments/'+HERE.name
USER=(ROOT/'username').read_text().strip();ACCOUNT=(ROOT/'account').read_text().strip()
def ssh(cmd):return subprocess.check_output(['ssh',USER+'@turing.iiit.ac.in',cmd],text=True)
def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def remote(script):return subprocess.check_output(['ssh',USER+'@turing.iiit.ac.in',"ssh node12 'cd "+REMOTE+" && python3 -'"],input=script,text=True)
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
LIMITS={'check':15,'worker_0':30,'worker_1':30,'eval2048_0':120,'eval2048_1':120,'queue_check':15,'generate_0_r1':180,'generate_1_r1':180,'validate_0_r1':60,'validate_1_r1':60,'validate_0':60,'validate_1':60,'generate_0':180,'generate_1':180,'capture_4':120,'capture_8':120,'train':60,'eval_0':300,'eval_1':300}
def submit(stage):
 reconcile()
 with (ROOT/'turing_budget.json').open('r+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);b=json.load(lock)
  assert b['concurrency_policy']['max_concurrent_gpus']==2
  assert sum(x['gpu_count'] for x in b['active_reservations'])+1<=2,'Assistant active/pending reservations exceed cap'
  minutes=30 if stage.startswith('check') else 180;hours=minutes/60;assert b['remaining']>=hours
  reservation=dict(reservation_id=HERE.name+'-'+stage,gpu_count=1,gpu_hours=hours,max_runtime_seconds=minutes*60,family=HERE.name,status='reserved_before_submission')
  b['active_reservations'].append(reservation);b['reserved_active']=round(b['reserved_active']+hours,6);b['remaining']=round(b['remaining']-hours,6)
  def persist():lock.seek(0);json.dump(b,lock,indent=2);lock.write('\n');lock.truncate();lock.flush()
  persist()
  cmd=['sbatch','--parsable','--account='+ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+str(minutes),'--job-name=sd-length-'+stage,'--output='+REMOTE+'/setup/'+stage+'-%j.log','--wrap','exec timeout '+str(minutes*60-60)+' bash '+shlex.quote(REMOTE+'/setup/'+stage+'.sh')]
  try:jid=ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  except Exception:
   # Keep uncertain submissions reserved; do not silently risk a duplicate.
   reservation['status']='submission_uncertain';persist();raise
  reservation.update(slurm_job_id=jid,status='submitted');persist()
 jobs=json.loads((HERE/'setup/jobs.json').read_text()) if (HERE/'setup/jobs.json').exists() else []
 jobs.append(dict(stage=stage,slurm_job_id=jid,gpu_count=1,max_minutes=minutes));write(HERE/'setup/jobs.json',jobs)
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
def pipeline():
 assert json.loads((HERE/'validation/scale_gate.json').read_text())['passed']
 state('rollout_generation; eval cap revised to2048')
 wait(['27629','27630'])
 for phase,stages in [('paired_feature_capture',['capture_4','capture_8']),('mapper_fit_export_validation',['train']),('paired_2048_cap_evaluation',['eval2048_0','eval2048_1'])]:
  state(phase);ids=[submit(x) for x in stages];wait(ids)
 # CPU report needs a node allocation after GPU workers exit.
 state('reporting');cmd=['sbatch','--parsable','--account='+ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=2','--mem=4G','--time=30','--job-name=sd-length-report','--output='+REMOTE+'/setup/report-%j.log','--wrap','python3 -c '+shlex.quote('from pathlib import Path; Path('+repr(REMOTE+'/setup/jobs.json')+').write_text('+repr((HERE/'setup/jobs.json').read_text())+')')+' && exec timeout 1740 bash '+REMOTE+'/evaluation2048/report.sh']
 jid=ssh(shlex.join(cmd)).strip().split(';')[0];write(HERE/'setup/report_job.json',{'job_id':jid});wait([jid]);state('complete_remote_report_ready')
if __name__=='__main__':
 try:
  if sys.argv[1]=='submit':submit(sys.argv[2])
  elif sys.argv[1]=='reconcile':print(reconcile())
  elif sys.argv[1]=='pipeline':pipeline()
 except Exception as e:state('stopped: '+repr(e));raise
