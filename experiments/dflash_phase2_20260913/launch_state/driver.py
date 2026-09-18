"""CPU-only coordinator inside the project tree; no GPU allocation submissions."""
import sys,json,time,subprocess,os
from pathlib import Path
Q=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/full_queue');Q.mkdir(exist_ok=True)
R=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');sys.path.insert(0,str(R));from common import config,release,read,put
from run import command
scope=read(R/'launch_state/scope.json');alloc=read(R/'launch_state/allocations.json');active={}
initial={'T1_capture':('node08','cache/T1/summary.json',4096),'T2_capture':('node08','cache/T2/summary.json',4096),'T3_capture':('node09','cache/T3/summary.json',4096),'T1_ar_math':('node08','measurements/T1_ar_math_part0.json',128),'T1_ar_gsm':('node08','measurements/T1_ar_gsm_part0.json',128),'T3_ar_math':('node09','measurements/T3_ar_math_part0.json',128),'T4_capture':('node09','t4/cache/manifest.json',4096),'T4_ar_eval':('node09','t4/measurements/ar.json',512)}
while True:
 for name,(proc,log) in list(active.items()):
  if proc.poll() is not None:
   if proc.returncode!=0 and not(Q/(name+'.failed')).exists():put(Q/(name+'.failed'),{'srun_exit':proc.returncode})
   log.close();del active[name]
 for name,(node,rel,n) in initial.items():
  p=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_phase2_20260913'/rel
  if p.exists():
   try:
    d=read(p);ok=len(d)==n if isinstance(d,list) else len(d.get('indices',[]))==n if 'indices' in d else d.get('complete') and (d.get('examples')==n or len(d.get('rows',[]))==n)
    if ok:put(Q/(name+'.done'),{'artifact':str(p),'verified_count':n})
   except (json.JSONDecodeError,OSError):pass
 def priority(j):
  if j['stage']=='eagle' or (j['stage']=='eval' and not j.get('cell') and j.get('method') in ['ar','native']):return 0
  if j['stage']=='train':return 0 if '_n4096_a32' in j['id'] else 3
  if j['stage']=='t4' and j['id'] in ['T4_mse','T4_auf','T4_decay','T4_body_auf','T4_body_decay']:return 0
  if j.get('cell') and j['stage']=='eval':return 1
  return 2
 for job in sorted(scope['jobs'],key=priority):
  name=job['id']
  if name in initial or any((Q/(name+s)).exists() for s in ['.done','.failed','.claim']):continue
  if not all((Q/(d+'.done')).exists() for d in job['dependencies']):continue
  node='node08' if job['pair'] in ['T1','T2'] else 'node09';local=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_phase2_20260913'
  try:
   if job['release']=='t4':assert read(local/'t4/readiness.json')['ready'] and (local/'t4/full_authorization.json').exists()
   elif job['release'] in ['eagle','eagle_serve']:assert read(local/'t1_eagle/readiness.json')['standalone_passed' if job['release']=='eagle' else 'serving_passed']
   else:
    # Receipt must use this node's own source hashes; verify in a lightweight helper there.
    c=config(local/'configs'/f'{job["pair"]}.json');receipt=read(local/'validation'/job['pair']/(job['release']+'.json'));assert receipt['passed'] and receipt['manual_audit']
  except (AssertionError,KeyError,FileNotFoundError):continue
  occupied=sum(1 for key,(nd,_,_) in initial.items() if nd==node and not(Q/(key+'.done')).exists())
  for claim in Q.glob('*.claim'):
   if not(Q/(claim.stem+'.done')).exists() and not(Q/(claim.stem+'.failed')).exists():
    z=read(claim)
    if z['node']==node:occupied+=z.get('gpus',1)
  if occupied+max(1,job['gpus'])>4:continue
  waiting_fit=any(j['pair']==job['pair'] and j['stage']=='train' and not any((Q/(j['id']+s)).exists() for s in ['.claim','.done','.failed']) and all((Q/(d+'.done')).exists() for d in j['dependencies']) for j in scope['jobs'])
  if waiting_fit and priority(job)>1 and occupied>=2:continue
  args=job.get('custom_command') or command(job)
  # run.command was imported through node08 scratch; runtime must use the execution-node path.
  args=[str(x).replace('/scratch/node08/yashas.kotre/spec_decode','/tmp/yashas.kotre/spec_decode') for x in args]
  if args[0]==sys.executable:args[0]='/home/yashas.kotre/opsd/.venv/bin/python'
  if args[0]=='torchrun':args[0]='/home/yashas.kotre/opsd/.venv/bin/torchrun'
  ng=max(1,job['gpus']);cmd=['srun','--jobid='+alloc[node],'--ntasks=1','--exact','--exclusive','--gres=gpu:'+str(ng),'--cpus-per-task='+str(6*ng),'--mem='+str(65*ng)+'G','--chdir=/tmp/yashas.kotre/spec_decode','env','OMP_NUM_THREADS=4','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','/home/yashas.kotre/opsd/.venv/bin/python','experiments/dflash_phase2_20260913/launch_state/stage_runner.py',name,*args]
  log=(Q/(name+'.log')).open('ab',buffering=0);proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);active[name]=(proc,log);put(Q/(name+'.claim'),{'pid':proc.pid,'allocation':alloc[node],'node':node,'gpus':ng,'command':cmd,'time':time.time()})
 put(Q/'progress.json',{'done':len(list(Q.glob('*.done'))),'failed':len(list(Q.glob('*.failed'))),'claimed':len(list(Q.glob('*.claim'))),'total':len(scope['jobs']),'time':time.time()})
 if all((Q/(j['id']+'.done')).exists() for j in scope['jobs']):break
 time.sleep(30)
