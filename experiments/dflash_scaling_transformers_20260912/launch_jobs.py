"""18 matched CE fits +72 Transformer evaluation shards. Eight physical GPUs total."""
from pathlib import Path
import sys,json,shlex,fcntl,subprocess
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
path=R/'setup/jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
variants=['maps_full','fusion_delta','body_r128','maps_r28','maps_r56','maps_r128']
c.reconcile()
def submit(d,node,stage,kind,worker,gpus,minutes,parents,hold,command):
 key=(d,stage,kind,worker)
 old=next((x for x in jobs if (x['domain'],x['stage'],x.get('kind'),x.get('worker'))==key),None)
 if old:return old['slurm_job_id']
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--gres=gpu:'+str(gpus),'--cpus-per-task='+str(8*gpus),'--mem='+str(48*gpus)+'G','--time='+str(minutes),'--job-name=sd-ce32-'+d+'-'+stage,'--output='+remote+'/setup/'+d+'_'+stage+'_'+str(kind)+'_'+str(worker)+'-%j.log','--wrap',command]
 if hold:args.insert(1,'--hold')
 if parents:args.insert(1,'--dependency=afterok:'+':'.join(parents));args.insert(1,'--kill-on-invalid-dep=yes')
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);cost=gpus*minutes/60;assert b['remaining']>=cost
  jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=gpus,gpu_hours=cost,max_runtime_seconds=minutes*60,family=R.name,status='held_for_audit' if hold else 'queued',depends_on=parents))
  b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(slurm_job_id=jid,domain=d,node=node,stage=stage,kind=kind,worker=worker,gpus=gpus,minutes=minutes,depends_on=parents,held=hold));path.write_text(json.dumps(jobs,indent=2));print(jid,d,stage,kind,worker,flush=True);return jid
cells=[(4096,a) for a in [8,24,64,128]]+[(n,32) for n in [8192,12288,16384]]
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 gate=submit(d,node,'preflight',None,None,2,30,[],True,'bash '+remote+'/preflight.sh '+d)
 for n,a in cells:
  cell=f'n{n}_a{a}'
  train=submit(d,node,'train',cell,None,2,30,[gate],True,'bash '+remote+'/job.sh '+d+f' {n} {a} fit')
  for method,parents,hold in [('maps',[],True),('body',[train],False)]:
   for worker in range(4):
    benchmark='/tmp/yashas.kotre/spec_decode/experiments/dflash_transformers_20260912/run.sh'
    args=f'--domain {d} --phase full --dtype bfloat16 --attention sdpa --suite scaling_{method}_{cell} --worker {worker} --workers 4 --methods scale_{method}_{cell}'
    submit(d,node,'mapper_eval' if method=='maps' else 'body_eval',cell,worker,1,45 if d=='kicad' else 20,parents,hold,'bash '+benchmark+' '+args)
stage='/home/yashas.kotre/spec_decode/scaling_tf_stage_20260912'
subprocess.run(['scp',str(path),c.USER+'@turing.iiit.ac.in:'+stage+'/jobs.json'],check=True)
subprocess.run(['scp',str(R/'stage_assets.py'),c.USER+'@turing.iiit.ac.in:'+stage+'/stage_assets.py'],check=True)
