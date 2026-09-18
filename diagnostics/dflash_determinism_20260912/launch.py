from pathlib import Path
import sys,json,shlex,fcntl,base64
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
c.reconcile()
(R/'setup').mkdir(exist_ok=True)
stage=sys.argv[1] if len(sys.argv)>1 else 'gate'
assert stage in ['gate','confirm','full']
profile=sys.argv[2] if len(sys.argv)>2 else 'optimized'
domains=sys.argv[3:] or ['math','nanocoder','kicad']
jobs=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
for d in domains:
 for side,worker,workers in [(side,w,(4 if d=='kicad' and stage=='full' else 1)) for side in ['ar','native'] for w in range(4 if d=='kicad' and stage=='full' else 1)]:
  if any(j['domain']==d and j['side']==side and j['phase']==stage and j.get('profile','optimized')==profile and j.get('worker',0)==worker for j in jobs):continue
  minutes=45 if stage in ['gate','confirm'] else 180
  with (ROOT/'turing_budget.json').open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=minutes/60
   remote='/tmp/yashas.kotre/spec_decode/diagnostics/'+R.name
   payload={name:base64.b64encode((R/name).read_bytes()).decode() for name in ['benchmark.py','run.sh']}
   install='from pathlib import Path;import base64;r=Path('+repr(remote)+');r.mkdir(parents=True,exist_ok=True);'+''.join('(r/'+repr(k)+').write_bytes(base64.b64decode('+repr(v)+'));' for k,v in payload.items())
   cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+str(minutes),'--job-name=sd-determinism-'+d+'-'+side+'-'+profile+'-'+stage,'--output='+remote+'/setup/'+d+'_'+side+'_'+profile+'_'+stage+'_part'+str(worker)+'-%j.log','--wrap','python3 -c '+shlex.quote(install)+' && '+f'SD_BATCH_INVARIANT={int(profile not in ["fast_workspace","fast_fixedgraph"])} bash {remote}/run.sh {d} --side {side} --phase {stage} --profile {profile} --worker {worker} --workers {workers}']
   jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
   b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family=R.name,status='submitted'))
   b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active']
   f.seek(0);json.dump(b,f,indent=2);f.truncate()
  jobs.append(dict(slurm_job_id=jid,domain=d,side=side,phase=stage,profile=profile,worker=worker,workers=workers,node='node09'));(R/'setup/jobs.json').write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
