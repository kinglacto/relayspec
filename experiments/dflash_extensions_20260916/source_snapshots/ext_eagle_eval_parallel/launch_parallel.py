"""Replace only owned collection jobs; six GPUs plus the existing two-GPU MLP fit."""
import json,subprocess,shlex,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent;rel=str(E.relative_to(ROOT));host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
def ssh(args):return subprocess.check_output(['ssh',host,shlex.join(args)],text=True)
for node in ['node08','node09']:
 base=f'/scratch/{node}/yashas.kotre/spec_decode'
 ssh(['mkdir','-p',f'{base}/{rel}/logs',f'{base}/{rel}/validation'])
 subprocess.run(['scp','-q',*[str(E/x) for x in ['parallel_capture.py','parallel_worker.sh','config.json','remaining_capture.json']],f'{host}:{base}/{rel}/'],check=True)
 subprocess.run(['scp','-q',str(E/'validation/eagle_capture_approved.json'),f'{host}:{base}/{rel}/validation/'],check=True)
 # Small pinned dependencies only, no model/feature duplication.
 for sub,files in [('dflash_phase2_20260913',['common.py','data.py','configs/T1.json']),('dflash_mse25_20260914',['sampling.py']),('dflash_mse50_20260914',['sampling.py'])]:
  for f in files:
   dst=f'{base}/experiments/{sub}/{f}';ssh(['mkdir','-p',str(Path(dst).parent)])
   subprocess.run(['scp','-q',str(ROOT/'experiments'/sub/f),host+':'+dst],check=True)
receipts=[]
for worker,node in enumerate(['node08','node09','node09','node09','node09']):
 name=f'ext_capture6_{worker}';minutes=45;reserve=.75
 with open(ROOT/'turing_budget.json.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);bp=ROOT/'turing_budget.json';b=json.loads(bp.read_text());assert b['remaining']>=reserve
  assert not any(x['key']==name for x in b['active_reservations'])
  # Six one-GPU captures + existing two-GPU fit <= 8. Its queued one-GPU
  # evaluation cannot start before that two-GPU fit releases its allocation.
  entry=dict(key=name,gpu_count=1,gpu_hours=reserve,node=node,status='reserved');b['active_reservations'].append(entry);b['reserved_active']+=reserve;b['remaining']-=reserve;bp.write_text(json.dumps(b,indent=2)+'\n')
  cmd=['sbatch','--parsable','--account=priyesh.shukla','--partition=u22','--qos=high',f'--nodelist={node}','--gres=gpu:1','--cpus-per-task=6','--mem=48G',f'--time={minutes}',f'--job-name={name}','--chdir=/tmp/yashas.kotre/spec_decode',f'--output=/tmp/yashas.kotre/spec_decode/{rel}/logs/%j.out',f'/scratch/{node}/yashas.kotre/spec_decode/{rel}/parallel_worker.sh',str(worker)]
  job=ssh(cmd).strip().split(';')[0];assert job.isdigit();entry.update(status='submitted',slurm_job_id=job);bp.write_text(json.dumps(b,indent=2)+'\n')
  receipts.append(dict(job_id=job,worker=worker,node=node,gpus=1));(E/'parallel_launch.json').write_text(json.dumps(receipts,indent=2)+'\n');print(receipts[-1],flush=True)
