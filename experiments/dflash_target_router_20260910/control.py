"""Resumable staged experiment. `prepare` is local; `launch` requires validation gate."""
import json,shlex,subprocess,time,hashlib,sys
from pathlib import Path

import controller as c
R=Path(__file__).resolve().parent
BASE='/tmp/yashas.kotre/spec_decode'
REMOTE=BASE+'/experiments/'+R.name

def put(path,x):c.write(path,x)
def recipe(v):
 p=R/'setup/variants'/f'{v.id}.json';p.parent.mkdir(parents=True,exist_ok=True);put(p,v.json());return str(Path(REMOTE)/p.relative_to(R))
def module_recipe(m):
 p=R/'setup/modules'/f'{m.id}.json';p.parent.mkdir(parents=True,exist_ok=True);put(p,m.__dict__);return str(Path(REMOTE)/p.relative_to(R))
def shell(stage,commands,extra=''):
 p=R/'setup'/f'{stage}.sh'
 script=f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH={REMOTE}
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME={BASE}/datasets/hf_cache
export XDG_CACHE_HOME={BASE}/experiments/dflash_transfer_cost_pilot_20260905/setup/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export TMPDIR={BASE}/ipc
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_NO_USAGE_STATS=1
export VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/vllm_config
{extra}
{commands}
'''
 if p.exists():assert p.read_text()==script,'Submitted recipes are immutable'
 else:p.write_text(script)
 return stage

def access():
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+c.NODE,'--cpus-per-task=1','--mem=2G','--time=10','--job-name=sd-sweep-access','--output=/dev/null','--wrap','sleep 580']
 jid=c.ssh(shlex.join(args)).strip().split(';')[0]
 for _ in range(100):
  if 'RUNNING' in c.ssh('squeue -h -j '+jid+' -o %T'):return jid
  time.sleep(3)
 raise RuntimeError('CPU access queued '+jid)
def sync():
 jid=access()
 try:
  # Source and recipes only. Never overwrite remote artifacts or copy caches locally.
  names=[p.name for p in R.iterdir() if p.is_file() and p.suffix=='.py']+['setup']
  c.ssh('ssh '+c.NODE+' '+shlex.quote('mkdir -p '+REMOTE))
  from sync_support import sync as transfer
  transfer(c,R,REMOTE)
  code="from pathlib import Path\nimport json\nr=Path('.')\nt=Path('../dflash_serving_traffic_20260909/setup')\nrows=json.loads((r/'setup/eval.json').read_text())\nlookup={(x['label'],x['group_id']):x['text'] for x in rows}\nfor rep in range(2):\n x=json.loads((t/f'requests_equal_requests_{rep}.json').read_text())\n for group in ['full','gate']:\n  for row in x[group]:row['text']=lookup[row['domain'],row['group_id']]\n (r/'setup'/f'requests_trial{rep}.json').write_text(json.dumps(x,indent=2)+'\\n')"
  c.remote(code)
 finally:c.ssh('scancel '+jid)
def fetch(relative):
 jid=access()
 try:
  data=c.remote('from pathlib import Path\nprint(Path('+repr(relative)+').read_text())')
  p=R/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data);return json.loads(data)
 finally:c.ssh('scancel '+jid)

def tasks(stages,gpus=1,minutes=60):
 sync();records=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
 known={x['stage']:x['slurm_job_id'] for x in records};pending=list(stages);running={}
 while pending or running:
  c.reconcile()
  while pending and len(running)<4:
   # Respect other assistant reservations, including the feature capture.
   b=json.loads((R.parents[1]/'turing_budget.json').read_text())
   stage=pending[0]
   if stage not in known and sum(x['gpu_count'] for x in b['active_reservations'])+gpus>4:break
   pending.pop(0);jid=known[stage] if stage in known else c.submit(stage,gpus=gpus,minutes=minutes);running[jid]=stage
  if running:
   raw=c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw')
   for line in raw.splitlines():
    a=line.split('|')
    if a[0] not in running:continue
    if a[1]=='COMPLETED':del running[a[0]]
    elif a[1].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'}:raise RuntimeError('Stage failed '+running[a[0]]+': '+a[1])
  if pending or running:time.sleep(20)
 c.reconcile()
