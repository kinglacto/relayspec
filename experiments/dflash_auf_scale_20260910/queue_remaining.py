"""Queue a dependency DAG, reserving future cost while enforcing <=4 running GPUs."""
import json,fcntl,shlex,itertools
from pathlib import Path
import control as c
from launch import EXTRA
R=Path(__file__).resolve().parent

def submit(stage,gpus,minutes,parents,condition):
 c.c.reconcile()
 with (c.c.ROOT/'turing_budget.json').open('r+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);b=json.load(lock)
  jobs=json.loads((R/'setup/jobs.json').read_text());assert not any(x['stage']==stage for x in jobs),'Already submitted'
  candidate='candidate';alljobs={x['slurm_job_id']:x for x in jobs};active={x['slurm_job_id']:x for x in b['active_reservations']}
  assert all('slurm_job_id' in x for x in b['active_reservations'])
  graph={k:v.get('depends_on',alljobs.get(k,{}).get('depends_on',[])) for k,v in {**alljobs,**active}.items()};graph[candidate]=parents
  weights={k:x['gpu_count'] for k,x in active.items()};weights[candidate]=gpus
  def ancestors(k):
   out=set(graph.get(k,[]))
   for p in list(out):out|=ancestors(p)
   return out
  anc={k:ancestors(k) for k in weights};keys=list(weights);width=0
  for bits in itertools.product([False,True],repeat=len(keys)):
   chosen=[k for k,on in zip(keys,bits) if on]
   if all(a not in anc[z] and z not in anc[a] for i,a in enumerate(chosen) for z in chosen[i+1:]):width=max(width,sum(weights[k] for k in chosen))
  assert width<=4,('Concurrent GPU DAG width',width)
  cost=gpus*minutes/60;assert b['remaining']>=cost
  reservation={'reservation_id':R.name+'-'+stage,'gpu_count':gpus,'gpu_hours':cost,'max_runtime_seconds':minutes*60,'family':R.name,'status':'reserved_before_submission','depends_on':parents,'dependency_condition':condition,'max_simultaneous_gpus_in_dependency_dag':width}
  b['active_reservations'].append(reservation);b['reserved_active']+=cost;b['remaining']-=cost
  b['dependency_queue_policy']='Future dependency-held jobs reserve budget immediately; concurrency is the maximum weighted antichain of recorded dependencies, capped at four running assistant GPUs. Queued at user request 2026-09-10.'
  def persist():lock.seek(0);json.dump(b,lock,indent=2);lock.write('\n');lock.truncate();lock.flush()
  persist()
  cmd=['sbatch','--parsable','--account='+c.c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+c.c.NODE,'--cpus-per-task='+str(8*gpus if gpus else 2),'--mem='+str(64*gpus if gpus else 8)+'G','--time='+str(minutes),'--job-name=sd-direct-'+stage,'--dependency='+condition+':'+':'.join(parents),'--kill-on-invalid-dep=yes','--output='+c.REMOTE+'/setup/'+stage+'-%j.log','--wrap','exec timeout '+str(minutes*60-60)+' bash '+shlex.quote(c.REMOTE+'/setup/'+stage+'.sh')]
  if gpus:cmd.insert(2,'--gres=gpu:'+str(gpus))
  try:jid=c.c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  except Exception:reservation['status']='submission_uncertain';persist();raise
  reservation.update(slurm_job_id=jid,status='queued_with_dependencies');persist()
 jobs.append({'stage':stage,'slurm_job_id':jid,'node':c.c.NODE,'gpu_count':gpus,'max_minutes':minutes,'depends_on':parents,'dependency_condition':condition});c.c.write(R/'setup/jobs.json',jobs)
 print('QUEUED',stage,jid,'after',parents,'max simultaneous GPUs',width,flush=True);return jid

def main():
 c.shell('train_resume_remaining','python resume_remaining.py',EXTRA)
 c.shell('finalize_all','python finalize_remote.py','export PYTHONPATH='+c.REMOTE)
 c.sync()
 # Confirm the CPU reporting dependency can import its installed packages.
 print(c.c.remote("import subprocess\nsubprocess.run(['/home/yashas.kotre/opsd/.venv/bin/python','-c','import numpy;print(\"REPORT_DEPENDENCIES_OK\")'],check=True)"))
 r=submit('train_resume_remaining',2,90,['30645','30646'],'afterany')
 evals=[submit('eval_'+str(w),1,60,[r],'afterok') for w in range(4)]
 f=submit('finalize_all',0,30,evals,'afterok')
 c.sync()
 c.c.write(R/'setup/queue_handoff.json',{'training':['30645','30646'],'resume':r,'evaluation':evals,'finalize':f,'remote_root':c.REMOTE,'maximum_running_gpus':4,'local_watcher_stopped':True,'completion_marker':'results/COMPLETE.json','local_fetch_on_next_connection':True})
 print(c.c.ssh('squeue -h -j '+','.join(['30645','30646',r,*evals,f])+' -o "%i|%T|%D|%R|%E"'))

if __name__=='__main__':main()
