"""Resumable staged experiment. `prepare` is local; `launch` requires validation gate."""
import json,shlex,subprocess,time,hashlib,sys
from pathlib import Path
from specs import *
import controller_r1 as c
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
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=1','--mem=2G','--time=10','--job-name=sd-sweep-access','--output=/dev/null','--wrap','sleep 580']
 jid=c.ssh(shlex.join(args)).strip().split(';')[0]
 for _ in range(100):
  if 'RUNNING' in c.ssh('squeue -h -j '+jid+' -o %T'):return jid
  time.sleep(3)
 raise RuntimeError('CPU access queued '+jid)
def sync():
 jid=access()
 try:
  # Source and recipes only. Never overwrite remote artifacts or copy caches locally.
  names=[p.name for p in R.iterdir() if p.is_file() and p.suffix=='.py']+['setup','upstream_reference']
  tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('mkdir -p '+REMOTE+' && tar -xf - -C '+REMOTE)],stdin=tar.stdout,check=True);tar.wait();assert tar.returncode==0
 finally:c.ssh('scancel '+jid)
def fetch(relative):
 jid=access()
 try:
  data=c.remote('from pathlib import Path\nprint(Path('+repr(relative)+').read_text())')
  p=R/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data);return json.loads(data)
 finally:c.ssh('scancel '+jid)

def tasks(stages):
 sync();records=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
 known={x['stage']:x['slurm_job_id'] for x in records};pending=list(stages);running={}
 while pending or running:
  c.reconcile()
  while pending and len(running)<4:
   # Respect other assistant reservations, including the feature capture.
   b=json.loads((R.parents[1]/'turing_budget.json').read_text())
   stage=pending[0]
   if stage not in known and sum(x['gpu_count'] for x in b['active_reservations'])>=4:break
   pending.pop(0);jid=known[stage] if stage in known else c.submit(stage);running[jid]=stage
  if running:
   raw=c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw')
   for line in raw.splitlines():
    a=line.split('|')
    if a[0] not in running:continue
    if a[1]=='COMPLETED':del running[a[0]]
    elif a[1].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'}:raise RuntimeError('Stage failed '+running[a[0]]+': '+a[1])
  if pending or running:time.sleep(20)
 c.reconcile()
def prepare():
 vs=reduced()
 for v in vs:
  recipe(v)
  for m in v.modules():module_recipe(m)
 put(R/'setup/frozen_variants.json',[v.json() for v in vs])
 put(R/'setup/contract.json',{'variants':18,'training_cap':4096,'epochs':3,'checkpoint':'final','dev':False,'eval_count':128,'eval_cap':2048,'controls':'reuse prior rollout study','max_assistant_gpus':2,'size_anchor':'added linear C; linear E/H','source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')}})
def launch():
 gate=json.loads((R/'validation/gate.json').read_text());assert gate['passed'] and gate['manually_audited']
 assert gate['source_sha256']=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')}
 prepare();vs=reduced()
 c.state('head_capture_train4096')
 tasks([shell('head_4096_train','SD_HEAD_CAPTURE=1 python capture_head.py 4096 train --count 16384')])
 mods={m.id:m for v in vs for m in v.modules()}
 c.state('training_final_epoch3')
 tasks([shell('fit_'+m.id,'python train.py '+shlex.quote(module_recipe(m))) for m in mods.values()])
 c.state('evaluation18')
 tasks([shell('eval_'+v.id,'python export.py '+shlex.quote(recipe(v))+'\npython benchmark_r2.py '+shlex.quote(recipe(v))+' --split eval --count 128 --tag eval') for v in vs])
 jid=access()
 try:c.remote('import report\nfrom pathlib import Path\nreport.report(Path("."))')
 finally:c.ssh('scancel '+jid)
 fetch('results/summary.json');c.state('complete')
if __name__=='__main__':
 try:
  if sys.argv[1]=='prepare':prepare()
  elif sys.argv[1]=='launch':launch()
  else:raise ValueError(sys.argv[1])
 except Exception as e:c.state('stopped: '+repr(e));raise
