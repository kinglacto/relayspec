import subprocess,shlex,json,fcntl
from pathlib import Path
r=Path(__file__).resolve().parent;root=r.parents[1];rel=r.relative_to(root);u=(root/'username').read_text().strip();account=(root/'account').read_text().strip();dst='/scratch/node09/yashas.kotre/spec_decode/'+str(rel)
def ssh(cmd):return subprocess.check_output(['ssh',u+'@turing.iiit.ac.in',cmd],text=True)
ssh('mkdir -p '+shlex.quote(dst));subprocess.run(['scp',str(r/'benchmark.py'),str(r/'run.sh'),u+'@turing.iiit.ac.in:'+dst+'/'],check=True,capture_output=True)
with (root/'turing_budget.json').open('r+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f)
 cmd=['sbatch','--parsable','--account='+account,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=4','--mem=48G','--time=45','--job-name=sd-native-map-profiles-r4','--output=/tmp/yashas.kotre/spec_decode/'+str(rel)+'/job-%j.log',dst+'/run.sh']
 jid=ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
 b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=.75,reserved_gpu_hours=.75,max_runtime_seconds=2700,family=r.name,status='submitted'));b['reserved_active']=sum(x.get('gpu_hours',x.get('reserved_gpu_hours',0)) for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 state=json.loads((root/'diagnostics/vllm_native_mapper_20260914/state.json').read_text());state.update(job_id=jid,status='submitted',gpus=1);(r/'state.json').write_text(json.dumps(state,indent=2));print(jid)
