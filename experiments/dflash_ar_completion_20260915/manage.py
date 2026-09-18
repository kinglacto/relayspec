"""Explicit Slurm submission with locked budget reservation; serving never auto-launched."""
from pathlib import Path
import json,fcntl,subprocess,shlex,datetime,sys
H=Path(__file__).resolve().parent;ROOT=H.parents[1];user=(ROOT/'username').read_text().strip();host=user+'@turing.iiit.ac.in'
remote='/scratch/node08/'+user+'/spec_decode/experiments/'+H.name
localroot='/tmp/'+user+'/spec_decode'
def ssh(cmd):return subprocess.check_output(['ssh',host,cmd],text=True).strip()
def save(p,d):q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def submit(name,minutes,args,hold=False):
 key='ar_completion_20260915_'+name
 with (ROOT/'turing_budget.json.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'turing_budget.json';b=json.loads(p.read_text());hours=minutes/60
  assert not any(r.get('key')==key for r in b['active_reservations'])
  assert b['remaining']>=hours,(b['remaining'],hours)
  r=dict(key=key,family='ar_completion_20260915',gpu_count=1,gpu_hours=hours,max_runtime_seconds=minutes*60,status='reserved_before_submission',node='node08')
  b['active_reservations'].append(r);b['reserved_active']+=hours;b['remaining']-=hours;save(p,b)
  command=['sbatch','--parsable','--partition=u22','--account=priyesh.shukla','--qos=high','--nodelist=node08','--nodes=1','--ntasks=1','--gres=gpu:1','--cpus-per-task=6','--mem=64G','--time='+str(minutes),'--job-name=ar-'+name,'--chdir='+localroot,'--output='+localroot+'/experiments/'+H.name+'/logs/'+name+'-%j.log']
  if hold:command+=['--hold']
  command+=['--wrap',shlex.join(['timeout','--signal=TERM',str(minutes*60-20),'bash',localroot+'/experiments/'+H.name+'/standalone.sh',*args])]
  try:jid=ssh(shlex.join(command)).split(';')[0];assert jid.isdigit()
  except Exception:
   b['active_reservations'].remove(r);b['reserved_active']-=hours;b['remaining']+=hours;save(p,b);raise
  r.update(slurm_job_id=jid,status='held' if hold else 'submitted');save(p,b)
 return dict(job_id=jid,name=name,minutes=minutes,held=hold,command=command)
if __name__=='__main__':
 assert not (H/'launch.json').exists(),'Do not duplicate submissions'
 ssh('mkdir -p '+shlex.quote(remote+'/logs'))
 subprocess.run(['scp',str(H/'standalone.py'),str(H/'standalone.sh'),host+':'+remote+'/'],check=True)
 result=[]
 save(H/'launch.json',result)
 for task,mins in [('math',80),('gsm',30),('code',45),('chat',40)]:
  result.append(submit('T2-'+task,mins,['--task',task],True));save(H/'launch.json',result)
 result.append(submit('T2-preflight',5,['--preflight']));save(H/'launch.json',result)
 print(json.dumps(result,indent=2))
