from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
c.reconcile();jobs=[]
for profile,worker,workers,node in [('sdpa',0,3,'node09'),('sdpa',1,3,'node09'),('sdpa',2,3,'node08'),('sdpa_math',0,3,'node09'),('sdpa_math',1,3,'node08'),('sdpa_math',2,3,'node08'),('eager',0,2,'node09'),('eager',1,2,'node08')]:
 d='math';remote='/tmp/yashas.kotre/spec_decode'
 script=f'cd {remote}\ntar xzf /home/yashas.kotre/spec_decode/transformers_20260912_code.tar.gz\nbash experiments/{R.name}/run.sh --domain math --phase comparison --dtype bfloat16 --suite comparison_{profile} --attention {profile} --worker {worker} --workers {workers}'
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=.75
  assert sum(j['gpu_count'] for j in b['active_reservations'])+1<=8
  cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=45','--job-name=sd-tf-audit-'+d,'--output='+remote+'/experiments/'+R.name+'/setup/'+f'math_{profile}_comparison_part{worker}-%j.log','--wrap',script]
  if node=='node08':cmd.insert(1,'--hold')
  jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=.75,max_runtime_seconds=2700,family=R.name,status='submitted'));b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(domain=d,profile=profile,worker=worker,workers=workers,node=node,slurm_job_id=jid));print(jobs[-1],flush=True)
(R/'setup/comparison_jobs.json').write_text(json.dumps(jobs,indent=2))
