"""Prepared T4 DAG. Dry-run by default; explicit --launch and authorization required."""
from pathlib import Path
import argparse,json,subprocess,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[2]
p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
# AR is measured once and reused by every method. No feature dependency on controls.
tasks=[('capture',[],240),('ar_eval',[],240),('native_eval',['ar_eval'],240),('mse',['capture'],120),('unfitted_eval',['mse','ar_eval'],240),('mse_eval',['mse','ar_eval'],240),('auf',['capture'],120),('decay',['capture'],120),('body_auf',['capture'],120),('body_decay',['capture'],120),('auf_eval',['auf','ar_eval'],240),('decay_eval',['decay','ar_eval'],240),('body_auf_eval',['body_auf','ar_eval'],240),('body_decay_eval',['body_decay','ar_eval'],240)]
if not a.launch:print(json.dumps(tasks,indent=2));raise SystemExit(0)
assert (R/'readiness.json').exists() and json.loads((R/'readiness.json').read_text())['ready']
assert (R/'full_authorization.json').exists(),'Full study is not authorized by preflight request'
host='yashas.kotre@turing.iiit.ac.in';remote='/tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913/t4';jobs={}
for stage,deps,minutes in tasks:
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=minutes/60
  cmd=['sbatch','--parsable','--account=priyesh.shukla','--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--ntasks=1','--cpus-per-task=6','--mem=100G','--time='+str(minutes),'--job-name=T4-'+stage,'--output=/home/yashas.kotre/spec_decode/phase2_shared_audit/T4-'+stage+'-%j.log','--wrap','bash '+remote+'/full_pipeline.sh '+stage]
  if deps:cmd+=['--dependency=afterok:'+':'.join(jobs[d] for d in deps),'--kill-on-invalid-dep=yes']
  jid=subprocess.check_output(['ssh',host,shlex.join(cmd)],text=True).strip().split(';')[0];assert jid.isdigit();jobs[stage]=jid;b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family='phase2_T4',status='queued'));b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 (R/'full_jobs.json').write_text(json.dumps(jobs,indent=2));print(stage,jid,flush=True)
