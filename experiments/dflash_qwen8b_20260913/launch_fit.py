"""Release a full one-epoch fit only after its two-update gate and complete cache."""
from pathlib import Path
import sys,json,subprocess,shlex,fcntl,hashlib,argparse
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['math','codealpaca']);a=p.parse_args();d=a.domain
summary=json.loads((R/f'modules/check_{d}/maps_full/summary.json').read_text());assert summary['optimizer_steps']==2 and summary['trainable_parameters']==83886080
for name in ['model.py','train.py','objectives.py']:assert hashlib.sha256((R/name).read_bytes()).hexdigest()==summary['source_sha256'][name]
items={x['source_index']:x for p in (R/'setup').glob(d+'_worker*.json') for x in json.loads(p.read_text())['records']};assert len(items)==4096 and len({x['group_id'] for x in items.values()})==4096
path=R/'setup/training_jobs.json';jobs=json.loads(path.read_text());assert not any(x['domain']==d and x['stage']=='full' for x in jobs)
script=R/f'setup/train_{d}.sh';script.write_text(f'''#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SD_DOMAIN={d} SD_ANCHORS=32 SD_EXAMPLES=4096 SD_OBJECTIVE=auf
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY experiments/dflash_qwen8b_20260913/prepare_training.py --domain {d}
$PY -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_qwen8b_20260913/train.py --kind maps_full --tag {d} --epochs 1 --snapshot-every 512
''')
subprocess.run(['scp',str(script),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(script.relative_to(root))],check=True)
c.reconcile()
with (root/'turing_budget.json').open('r+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=2
 remote='/tmp/yashas.kotre/spec_decode/'+str(script.relative_to(root))
 cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node08','--gres=gpu:2','--cpus-per-task=16','--mem=96G','--time=60','--job-name=sd-8b-'+d+'-fit','--output='+remote+'-%j.log','--wrap','bash '+remote]
 jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
 b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=2,gpu_hours=2,max_runtime_seconds=3600,family=R.name,status='queued'));b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
jobs.append(dict(slurm_job_id=jid,domain=d,stage='full',gpus=2,max_minutes=60));path.write_text(json.dumps(jobs,indent=2));print(jid,d)
