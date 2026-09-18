"""Reserve continuation allocations; each waits for its prior allocation to end."""
from pathlib import Path
import json,fcntl,subprocess,shlex
R=Path(__file__).resolve().parent;root=R.parents[2];out=R/'continuation_allocations.json'
assert not out.exists(),'Do not resubmit continuation allocations'
result={}
with (root/'turing_budget.json').open('r+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f)
 def save():f.seek(0);json.dump(b,f,indent=2);f.write('\n');f.truncate();f.flush()
 for node,old in json.loads((R/'allocations.json').read_text()).items():
  assert b['remaining']>=32
  res={'gpu_count':4,'gpu_hours':32,'max_runtime_seconds':28800,'family':'phase2_full','status':'reserved_before_submission','depends_on':old,'node':node}
  b['active_reservations'].append(res);b['reserved_active']+=32;b['remaining']-=32;save()
  args=['sbatch','--parsable','--partition=u22','--account=priyesh.shukla','--qos=high','--nodelist='+node,'--nodes=1','--ntasks=1','--gres=gpu:4','--cpus-per-task=28','--mem=300G','--time=08:00:00','--dependency=afterany:'+old,'--job-name=phase2-next-'+node,'--chdir=/home/yashas.kotre/spec_decode','--output=/home/yashas.kotre/spec_decode/phase2_shared_audit/full-next-'+node+'-%j.log','--wrap=sleep 28700']
  v=subprocess.run(['ssh','yashas.kotre@turing.iiit.ac.in',shlex.join(args)],capture_output=True,text=True)
  if v.returncode:raise RuntimeError('Submission uncertain; reservation retained: '+v.stderr)
  jid=v.stdout.strip().split(';')[0];assert jid.isdigit();res.update(slurm_job_id=jid,status='submitted');save();result[node]=jid;out.write_text(json.dumps(result,indent=2)+'\n');print(node,jid,flush=True)
