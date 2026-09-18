from pathlib import Path
import sys,json,fcntl,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1];remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
path=R/'setup/client_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else [];c.reconcile()
def submit(stage,policy,mode,gpus,minutes,parents,hold,command):
 old=next((x for x in jobs if (x['stage'],x['policy'],x['mode'])==(stage,policy,mode)),None)
 if old:return old['slurm_job_id']
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--cpus-per-task='+str(8 if gpus else 2),'--mem='+('48G' if gpus else '12G'),'--time='+str(minutes),'--job-name=sd-peak-'+stage+'-'+str(mode),'--output='+remote+f'/setup/{stage}_{policy}_{mode}-%j.log','--wrap',command]
 if gpus:args.insert(1,'--gres=gpu:1')
 if parents:args.insert(1,'--dependency=afterok:'+':'.join(parents));args.insert(1,'--kill-on-invalid-dep=yes')
 if hold:args.insert(1,'--hold')
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);cost=gpus*minutes/60;assert b['remaining']>=cost
  jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=gpus,gpu_hours=cost,max_runtime_seconds=minutes*60,family=R.name,status='queued',depends_on=parents));b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(slurm_job_id=jid,stage=stage,policy=policy,mode=mode,gpus=gpus,minutes=minutes,depends_on=parents,held=hold));path.write_text(json.dumps(jobs,indent=2));print(jid,stage,policy,mode,flush=True);return jid
assert 'COMPLETED' in c.ssh('sacct -n -X -j 33102 --format=State'), 'Router/bank readiness check incomplete'
for clients in [1,4,8,16,32]:
 for mode in ['ar','native','mapped']:
  gate=submit(f'gate_c{clients}','oracle',mode,1,45,[],False,'bash '+remote+f'/run.sh oracle {mode} gate {clients} 32')
  submit(f'full_c{clients}','oracle',mode,1,120,[gate],True,'bash '+remote+f'/run.sh oracle {mode} full {clients} 32')
