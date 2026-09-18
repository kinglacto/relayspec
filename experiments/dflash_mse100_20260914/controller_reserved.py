"""Existing allocations only; count all their live steps, including old evaluations."""
import json,subprocess,time,re,fcntl,os
from pathlib import Path
ROOT=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_mse50_20260914')
ROOT9=Path('/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_mse50_20260914')
lock=(ROOT/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
alloc={'node08':'33992','node09':'33993'}
roots={'node08':ROOT,'node09':ROOT9}
active={}
def ready(stage):
 return all(Path(p).exists() for p in stage.get('requires',[]))
def occupancy():
 # Failure to query scheduler is unresolved; launch nothing on such a poll.
 raw=subprocess.check_output(['scontrol','show','step','-o'],text=True)
 used={n:0 for n in alloc};seen=set()
 for line in raw.splitlines():
  sid=re.search(r'StepId=(\S+)',line)
  if not sid or sid[1].split('.')[0] not in alloc.values():continue
  node=next(n for n,j in alloc.items() if j==sid[1].split('.')[0])
  g=re.search(r'TRES=\S*?gres/gpu=(\d+)',line)
  if g:used[node]+=int(g[1])
  pid=re.search(r'SrunHost:Pid=\S+:(\d+)',line)
  if pid:seen.add(int(pid[1]))
 for name,(p,f,s) in active.items():
  if p.poll() is None and p.pid not in seen:used[s['node']]+=s['gpus']
 return used
while True:
 for name,(p,f,s) in list(active.items()):
  if p.poll() is not None:
   q=roots[s['node']]/'queue';q.mkdir(exist_ok=True)
   if p.returncode and not (q/(name+'.failed')).exists():
    (q/(name+'.failed')).write_text(json.dumps({'srun_exit':p.returncode}))
   f.close();del active[name]
 stages=json.loads((ROOT/'stages.json').read_text())
 # Never claim work against a pending, missing or terminal follow-on allocation.
 try:
  queue=subprocess.check_output(['squeue','-h','-j',','.join(alloc.values()),'-o','%i %T'],text=True)
  running={line.split()[0] for line in queue.splitlines() if len(line.split())==2 and line.split()[1]=='RUNNING'}
 except subprocess.CalledProcessError:
  time.sleep(10);continue
 stages=[stage for stage in stages if alloc[stage['node']] in running]
 try:used=occupancy()
 except subprocess.CalledProcessError:
  time.sleep(10);continue
 pending_two_gpu_gate=any(s['gpus']==2 and s['id'].endswith('_train_gate') and ready(s) and not any((roots[s['node']]/'queue'/(s['id']+suffix)).exists() for suffix in ('.done','.failed','.claim')) for s in stages)
 # Reserve two slots on nodes with a ready two-GPU stage, preventing
 # an endless stream of one-GPU evaluations from starving the final fit.
 pending_two_nodes={s['node'] for s in stages if s['gpus']==2 and ready(s)
  and not any((roots[s['node']]/'queue'/(s['id']+suffix)).exists()
              for suffix in ('.done','.failed','.claim'))}
 for s in stages:
  root=roots[s['node']];q=root/'queue';q.mkdir(exist_ok=True);name=s['id']
  if s['gpus']==1 and s['node'] in pending_two_nodes and used[s['node']]+1>2:continue
  if pending_two_gpu_gate and s['gpus']==1:continue
  if any((q/(name+suffix)).exists() for suffix in ('.done','.failed','.claim')) or not ready(s):continue
  if sum(used.values())+s['gpus']>8 or used[s['node']]+s['gpus']>4:continue
  cmd=['srun','--jobid='+alloc[s['node']],'--ntasks=1','--exact','--exclusive','--gres=gpu:'+str(s['gpus']),'--cpus-per-task='+str(6*s['gpus']),'--mem='+str(65*s['gpus'])+'G','--chdir=/tmp/yashas.kotre/spec_decode','env','OMP_NUM_THREADS=4','/home/yashas.kotre/opsd/.venv/bin/python','experiments/dflash_mse50_20260914/stage_runner.py',name,*s['command']]
  f=(q/(name+'.log')).open('ab',buffering=0)
  p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
  (q/(name+'.claim')).write_text(json.dumps({'pid':p.pid,'node':s['node'],'gpus':s['gpus'],'command':cmd},indent=2))
  active[name]=(p,f,s);used[s['node']]+=s['gpus'];print('START',name,s['node'],flush=True)
  break
 (ROOT/'controller_status.json').write_text(json.dumps({'observed_gpu_use':used,'active_owned_stages':list(active),'updated_unix':time.time()},indent=2))
 time.sleep(10)
