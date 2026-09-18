"""Eight-GPU evaluation only: fresh baselines, then all18 existing checkpoints."""
from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
stage=sys.argv[1];assert stage in ['baselines','architectures']
domains=sys.argv[2:] or ['math','nanocoder','kicad']
variants=['maps_full','fusion_delta','body_r128','maps_r28','maps_r56','maps_r128']
path=R/'setup/rerun_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
parents=[x['slurm_job_id'] for x in jobs if x['stage']=='baselines']
if stage=='architectures':assert len(parents)==24
c.reconcile()
for d in domains:
 for worker in range(8):
  if any(x['stage']==stage and x['domain']==d and x['worker']==worker for x in jobs):continue
  node='node08' if worker<4 else 'node09';minutes=(240 if stage=='architectures' else 120) if d=='kicad' else 90
  remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
  args=f'--domain {d} --phase full --dtype bfloat16 --attention sdpa --suite rerun_{stage} --worker {worker} --workers 8 --methods '+('ar native' if stage=='baselines' else ' '.join(variants))
  cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--gres=gpu:1','--cpus-per-task=8','--mem=48G','--time='+str(minutes),'--job-name=sd-tf-'+stage+'-'+d,'--output='+remote+f'/setup/rerun_{stage}_{d}_part{worker}-%j.log','--wrap','bash '+remote+'/run.sh '+args]
  if parents and stage=='architectures':cmd.insert(1,'--dependency=afterok:'+':'.join(parents))
  with (ROOT/'turing_budget.json').open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['concurrency_policy']['max_concurrent_gpus']==8;assert b['remaining']>=minutes/60
   jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
   b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family=R.name,status='submitted'))
   b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
  jobs.append(dict(slurm_job_id=jid,node=node,stage=stage,domain=d,worker=worker,workers=8,minutes=minutes,depends_on=parents if stage=='architectures' else []));path.write_text(json.dumps(jobs,indent=2));print(jobs[-1]['slurm_job_id'],stage,d,worker,node,flush=True)
