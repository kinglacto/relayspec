"""Bounded allocation worker; atomic claims, no extra dependencies or submissions."""
import argparse,fcntl,os,subprocess,time
from common import *
from run import command

def main():
 p=argparse.ArgumentParser();p.add_argument('--queue',required=True);p.add_argument('--gpus',type=int,default=4);a=p.parse_args();q=Path(a.queue);q.mkdir(parents=True,exist_ok=True)
 manifest=read(R/'setup/manifest.json');permit=read(q/'authorization.json')
 if not(permit.get('launch_authorized') and permit.get('manifest_sha256')==digest(manifest)):raise RuntimeError('No explicit manifest launch authorization')
 visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(visible)==a.gpus and a.gpus<=4
 slot=None
 for number in range(2):
  candidate=(q/f'worker-slot-{number}.lock').open('a')
  try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB);slot=candidate;break
  except BlockingIOError:candidate.close()
 if slot is None:raise RuntimeError('Two workers already active: eight-GPU concurrency cap')
 active={};jobs=manifest['jobs']
 while True:
  for name,(proc,devices,log) in list(active.items()):
   if proc.poll() is not None:
    code=proc.returncode;put(q/(name+'.done' if code==0 else name+'.failed'),{'exit_code':code,'node':os.uname().nodename});log.close();del active[name]
  free=[g for g in visible if all(g not in x[1] for x in active.values())]
  with (q/'lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for job in jobs:
    name=job['id']
    pair_config=config(R/'configs'/f'{job["pair"]}.json')
    if pair_config.get('execution_node')!=os.uname().nodename:continue
    if job['stage'] in ['serve','serve_export'] and not permit.get('serve_authorized'):continue
    if job['gpus']>len(free) or any((q/(name+suffix)).exists() for suffix in ['.claim','.done','.failed']):continue
    if not all((q/(d+'.done')).exists() for d in job['dependencies']):continue
    try:release(config(R/'configs'/f'{job["pair"]}.json'),job['release'])
    except (RuntimeError,ValueError,FileNotFoundError):continue
    devices=free[:job['gpus']];free=free[job['gpus']:]
    put(q/(name+'.claim'),{'node':os.uname().nodename,'pid':os.getpid(),'devices':devices,'time':time.time()})
    log=(q/(name+'.log')).open('a');env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(devices),'OMP_NUM_THREADS':'8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    proc=subprocess.Popen(command(job),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);active[name]=(proc,devices,log)
  if not active:
   # Keep free slots available while another worker is making progress.
   other_active=[p for p in q.glob('*.claim') if not (q/(p.stem+'.done')).exists() and not (q/(p.stem+'.failed')).exists()]
   if other_active:time.sleep(10);continue
   # No remaining runnable work: release this allocation.
   pending=[j['id'] for j in jobs if not (q/(j['id']+'.done')).exists()]
   put(q/(os.uname().nodename+'_idle.json'),{'pending':pending,'reason':'no released ready jobs on this node'});break
  time.sleep(10)
if __name__=='__main__':main()
