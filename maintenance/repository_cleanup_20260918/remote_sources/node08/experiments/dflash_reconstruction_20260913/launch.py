from pathlib import Path
import sys,json,subprocess,shlex,fcntl,argparse
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
p=argparse.ArgumentParser();p.add_argument('--stage',choices=['gate','full'],required=True);a=p.parse_args()
c.reconcile();remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
jobs=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
def submit(d,node,stage,gpus,minutes,parents=[],worker=None):
 existing=next((x for x in jobs if x['domain']==d and x['stage']==stage and x.get('worker')==worker),None)
 if existing:return existing['job_id']
 cmd=f'bash {remote}/job.sh {stage} {d}'+(' '+str(worker) if worker is not None else '')
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--gres=gpu:'+str(gpus),'--cpus-per-task='+str(8*gpus),'--mem='+str(48*gpus)+'G','--time='+str(minutes),'--job-name=sd-mse-'+d+'-'+stage,'--output='+remote+'/setup/'+d+'_'+stage+'_'+str(worker)+'-%j.log','--wrap',cmd]
 if parents:args+=['--dependency=afterok:'+':'.join(parents),'--kill-on-invalid-dep=yes']
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);cost=gpus*minutes/60;assert b['remaining']>=cost,(b['remaining'],cost)
  jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append({'slurm_job_id':jid,'gpu_count':gpus,'gpu_hours':cost,'max_runtime_seconds':minutes*60,'family':R.name,'status':'queued','depends_on':parents});b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(job_id=jid,domain=d,node=node,stage=stage,worker=worker,gpus=gpus,minutes=minutes,dependencies=parents));(R/'setup/jobs.json').write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True);return jid
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 if a.stage=='gate':submit(d,node,'gate',1,15)
 else:
  assert (R/f'validation/{d}_approved.json').exists()
  cap=submit(d,node,'capture',1,120 if d=='kicad' else 45)
  fit=submit(d,node,'train',2,30,[cap])
  for w in range(2):submit(d,node,'eval',1,90 if d=='kicad' else 30,[fit],w)
