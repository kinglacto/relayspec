"""Resumable staged experiment. `prepare` is local; `launch` requires validation gate."""
import json,shlex,subprocess,time,hashlib,sys
from pathlib import Path
from specs import *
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
  while pending and len(running)<2:
   # Respect other assistant reservations, including the feature capture.
   b=json.loads((R.parents[1]/'turing_budget.json').read_text())
   stage=pending[0]
   if stage not in known and sum(x['gpu_count'] for x in b['active_reservations'])>=2:break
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
def phase(vs,name):
 modules={m.id:m for v in vs for m in v.modules()}
 stages=[]
 for m in modules.values():stages.append(shell('fit_'+m.id,'python train.py '+shlex.quote(module_recipe(m))))
 tasks(stages)
 stages=[]
 for v in vs:
  p=shlex.quote(recipe(v));stages.append(shell('dev_'+v.id,'python export.py '+p+'\npython benchmark_r2.py '+p+' --split dev --count 128 --tag dev'))
 tasks(stages)
 # Retrieve compact dev scores only; final evaluation is deferred until selection freezes.
 jid=access()
 try:
  code="""import json
from pathlib import Path
out={}
for p in Path('measurements/dev').glob('*-r0.jsonl'):
 rows=[json.loads(x) for x in p.read_text().splitlines()]
 assert len(rows)==128 and all(x['timing_valid'] for x in rows)
 out[p.name.removesuffix('-r0.jsonl')]=sum(x['wall_seconds'] for x in rows)
print(json.dumps(out))
"""
  scores=json.loads(c.remote(code))
 finally:c.ssh('scancel '+jid)
 put(R/'setup'/f'{name}_scores.json',scores);return scores

def prepare():
 (R/'setup').mkdir(exist_ok=True)
 for v in initial():
  recipe(v)
  for m in v.modules():module_recipe(m)
 contract={'rollout_lengths':LENGTHS,'sizes':SIZES,'seed':42,'initial_variants':72,'staged_adapted_variants':112,'selection':'128 dev prompts, summed request latency; retain C-only and CEH winners independently for each length','eval':'128 fixed NuminaMath prompts; max2048 output tokens; greedy non-thinking vLLM L40S','cache':'25% segment-stratified fixed positions; shorter caps slice shared4096 cache','head':'two recorded response anchors/example; native vLLM D4 blocks; all15 proposed states per block','standalone_naive_control':False,'single_interface_context':'live T4 execution with independent KV','max_assistant_gpus':2,'gate':'small runtime/teacher/head-capture validation, then audited gate.json required for launch','source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')}}
 put(R/'setup/contract.json',contract)
 print(json.dumps(contract,indent=2))

def launch():
 gate=json.loads((R/'validation/gate.json').read_text());assert gate['passed'] and gate['manually_audited']
 assert gate['source_sha256']=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')},'Source changed after validation'
 manifest=json.loads((R.parent/'dflash_features25_20260906/manifest.json').read_text());assert manifest['complete']
 c.state('full_sweep_head_capture')
 tasks([shell(f'head_{l}_{s}',f'SD_HEAD_CAPTURE=1 python capture_head.py {l} {s} --count {n}') for l in LENGTHS for s,n in [('train',16384),('dev',256)]])
 c.state('main_screen');all_variants=initial();scores=phase(all_variants,'main')
 best_c={};best_all={}
 for l in LENGTHS:
  pool=screen(l);best_c[l]=min([v for v in pool if v.context and v.embedding is None],key=lambda v:scores[v.id]);best_all[l]=min([v for v in pool if v.context and v.embedding],key=lambda v:scores[v.id])
 ordered=[v for l in LENGTHS for v in order_screen(best_all[l])];scores.update(phase(ordered,'order'));all_variants+=ordered
 for l in LENGTHS:best_all[l]=min([best_all[l],*order_screen(best_all[l])],key=lambda v:scores[v.id])
 sized=[v for l in LENGTHS for best in (best_c[l],best_all[l]) for v in sizes(best)];phase(sized,'sizes');all_variants+=sized
 assert len({v.id for v in all_variants})==112
 put(R/'setup/frozen_variants.json',[v.json() for v in all_variants]);c.state('frozen_final_evaluation')
 stages=[shell('eval_'+v.id,'python benchmark_r2.py '+shlex.quote(recipe(v))+' --split eval --count 128 --tag eval') for v in all_variants]
 stages+=[shell('eval_'+mode,'python benchmark_r2.py '+mode+' --split eval --count 128 --tag eval') for mode in ('ar4','native4','ar8','native8')]
 tasks(stages)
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
