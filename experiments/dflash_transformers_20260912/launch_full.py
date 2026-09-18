"""Explicit launch after audited exact-agreement release and precision decision."""
from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
precision=sys.argv[1];assert precision in ['bfloat16','float32']
variants=['maps_full','fusion_delta','body_r128','maps_r28','maps_r56','maps_r128']
for d in ['math','kicad','nanocoder']:
 release=json.loads((R/'validation'/f'{d}_{precision}_release.json').read_text())
 assert release['passed'] and release['exact_required'] and release['manually_audited']
 assert release['variants']==variants
 assert release['attention_backend']=='sdpa_math'
assert json.loads((R/'setup/precision_decision.json').read_text())['approved_precision']==precision
c.reconcile();path=R/'setup/full_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
for domain in ['math','nanocoder','kicad']:
 workers=4
 for worker in range(workers):
  if any(j['domain']==domain and j['worker']==worker for j in jobs):continue
  minutes=180 if domain=='kicad' else 90;remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
  with (ROOT/'turing_budget.json').open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);budget=json.load(f);assert budget['remaining']>=minutes/60
   args=f'--domain {domain} --phase full --attention sdpa_math --dtype {precision} --suite architectures --worker {worker} --workers {workers} --variants '+ ' '.join(variants)
   cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+str(minutes),'--job-name=sd-tf-full-'+domain,'--output='+remote+f'/setup/{domain}_full_part{worker}-%j.log','--wrap','bash '+remote+'/run.sh '+args]
   jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
   budget['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family=R.name,status='submitted'))
   budget['reserved_active']=sum(x['gpu_hours'] for x in budget['active_reservations']);budget['remaining']=budget['approved']-budget['used']-budget['reserved_active'];f.seek(0);json.dump(budget,f,indent=2);f.truncate()
  jobs.append(dict(slurm_job_id=jid,domain=domain,worker=worker,workers=workers,dtype=precision,node='node09'));path.write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
