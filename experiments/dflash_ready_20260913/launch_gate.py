"""Submit a bounded standalone gate; full runs need a separate audited release."""
import argparse,json,fcntl,shlex,sys
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--node',choices=['node08','node09'],required=True);p.add_argument('--retry',action='store_true');p.add_argument('--minutes',type=int);p.add_argument('--after');p.add_argument('--phase',choices=['gate','full'],default='gate');a=p.parse_args();minutes=a.minutes or (30 if a.phase=='gate' else 120);assert 1<=minutes<=240;cost=minutes/60
t=next(x for x in json.loads((R/'setup/launch_plan.json').read_text())['tasks'] if x['id']==a.task)
assert t['platform']=='l40s' and not t['unresolved']
gate_lock=(R/'setup/.gate_jobs.lock').open('a');fcntl.flock(gate_lock,fcntl.LOCK_EX)
path=R/'setup/gate_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
previous=[x for x in jobs if x['task']==a.task and x.get('phase','gate')==a.phase]
if previous:
 assert a.retry,'Already submitted; use --retry only after diagnosis.'
 old=previous[-1]['slurm_job_id']
 state=c.ssh('sacct -X -n -P -j '+old+' --format=JobID,State').strip().split('|')[1]
 assert state in ['FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED'],state
c.reconcile();remote='/tmp/yashas.kotre/spec_decode'
cmd='cd '+remote+' && /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_ready_20260913/run_task.py '+shlex.quote(a.task)+' --phase '+a.phase+' --execute'
args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+a.node,'--gres=gpu:1','--cpus-per-task=8','--mem=48G','--time='+str(minutes),'--job-name=sd-ready-'+a.task,'--output='+remote+'/experiments/dflash_ready_20260913/setup/'+a.task+'-%j.log','--wrap',cmd]
if a.after:args[1:1]=['--dependency=afterok:'+a.after,'--kill-on-invalid-dep=yes']
with (ROOT/'turing_budget.json').open('r+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=cost and b['concurrency_policy']['max_concurrent_gpus']==8
 jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit()
 b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=cost,max_runtime_seconds=minutes*60,family=R.name,status='queued'))
 b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
jobs.append(dict(task=a.task,node=a.node,slurm_job_id=jid,phase=a.phase,minutes=minutes));path.write_text(json.dumps(jobs,indent=2));print(jid,a.task)
