from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
c.reconcile()
stage=sys.argv[1] if len(sys.argv)>1 else 'gate'
assert stage in ['gate','full']
profile=sys.argv[2] if len(sys.argv)>2 else 'optimized'
domains=sys.argv[3:] or ['math','nanocoder','kicad']
jobs=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
for d in domains:
 for side,worker,workers in [(side,w,(4 if d=='kicad' and stage=='full' else 1)) for side in ['ar','native'] for w in range(4 if d=='kicad' and stage=='full' else 1)]:
  if any(j['domain']==d and j['side']==side and j['phase']==stage and j.get('profile','optimized')==profile and j.get('worker',0)==worker for j in jobs):continue
  minutes=60 if stage=='gate' else 180
  with (ROOT/'turing_budget.json').open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=minutes/60
   remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
   cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+str(minutes),'--job-name=sd-perf-'+d+'-'+side+'-'+profile+'-'+stage,'--output='+remote+'/setup/'+d+'_'+side+'_'+profile+'_'+stage+'_part'+str(worker)+'-%j.log','--wrap',f'SD_BATCH_INVARIANT={int(profile in ["legacy","compiled_invariant"])} bash {remote}/run.sh {d} --side {side} --phase {stage} --profile {profile} --worker {worker} --workers {workers}']
   jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
   b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family=R.name,status='submitted'))
   b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active']
   f.seek(0);json.dump(b,f,indent=2);f.truncate()
  jobs.append(dict(slurm_job_id=jid,domain=d,side=side,phase=stage,profile=profile,worker=worker,workers=workers,node='node09'));(R/'setup/jobs.json').write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
