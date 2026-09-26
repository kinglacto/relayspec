"""Explicit cap-only native/maps_full rerun; no AR or training."""
from pathlib import Path
import sys,json,shlex,subprocess,fcntl
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'))
import controller as c
c.reconcile()
phase=sys.argv[1];assert phase in ['gate','full']
receipt=R/'setup/cap8192_jobs.json'
jobs=json.loads(receipt.read_text()) if receipt.exists() else []
if phase=='full':
 parents=[j['id'] for j in jobs if j['phase']=='gate'];assert len(parents)==2
 out=c.ssh('sacct -nP -j '+','.join(parents)+' --format=JobID,State')
 states=dict(line.split('|')[:2] for line in out.splitlines() if line)
 assert all(states.get(p)=='COMPLETED' for p in parents),states
for domain,node in [('math','node08'),('nanocoder','node09')]:
 for part in range(1 if phase=='gate' else 4):
  if any(j['phase']==phase and j['domain']==domain and j['part']==part for j in jobs):continue
  remote='/tmp/yashas.kotre/spec_decode/experiments/dflash_transformers_20260912'
  args=['--domain',domain,'--phase',phase,'--suite','cap8192_20260919','--dtype','bfloat16','--attention','sdpa','--max-tokens','8192','--methods','native','maps_full','--worker',str(part),'--workers',str(1 if phase=='gate' else 4)]
  with (ROOT/'turing_budget.json').open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=0.25
   assert sum(x['gpu_count'] for x in b['active_reservations'])<8
   cmd=['sbatch','--parsable','-A',c.ACCOUNT,'-p','u22','--qos=high','-w',node,'--gres=gpu:1','-c','4','--mem=48G','-t','00:15:00','-J','sd-cap8192-'+domain,'-o',remote+'/setup/cap8192_'+phase+'_'+domain+'_'+str(part)+'-%j.log','--wrap','bash '+remote+'/run.sh '+shlex.join(args)]
   jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
   b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=0.25,max_runtime_seconds=900,family='cap8192_20260919',status='submitted'))
   b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
  jobs.append(dict(id=jid,domain=domain,node=node,part=part,phase=phase,args=args));receipt.write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
