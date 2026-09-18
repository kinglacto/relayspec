"""T1 sweep only. Released fits, existing checkpoints, resumable task evaluation."""
from pathlib import Path
import json,subprocess,time,shutil,hashlib
R=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');R9=Path('/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');Q=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/full_queue');PY='/home/yashas.kotre/opsd/.venv/bin/python';TR='/home/yashas.kotre/opsd/.venv/bin/torchrun';active={}
def exists(n,s):return (Q/(n+s)).exists()
def occupied(node):
 total=0
 for f in Q.glob('T1_*.claim'):
  if exists(f.stem,'.done') or exists(f.stem,'.failed'):continue
  z=json.loads(f.read_text())
  if z.get('node')==node:total+=z['gpus']
 return total

def waiting_fit(node):
 return any(('node09' if c['loss']=='mse' else 'node08')==node and not c['reuse'] and (R/'t1_sweep'/('ready_'+c['loss']+'.json')).exists() and not any(exists(c['id'],s) for s in ['.done','.failed','.claim']) for c in fits)

def launch(n,node,g,args):
 alloc=json.loads((R/'launch_state/allocations.json').read_text())[node]
 cmd=['srun','--jobid='+alloc,'--ntasks=1','--exact','--exclusive','--gres=gpu:'+str(g),'--cpus-per-task='+str(6*g),'--mem='+str(65*g)+'G','--chdir=/tmp/yashas.kotre/spec_decode','env','OMP_NUM_THREADS=4',PY,'experiments/dflash_phase2_20260913/launch_state/stage_runner.py',n,*args]
 f=(Q/(n+'.log')).open('ab',buffering=0);p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);active[n]=(p,f);(Q/(n+'.claim')).write_text(json.dumps({'pid':p.pid,'allocation':alloc,'node':node,'gpus':g,'command':cmd}));print('START',n,node,flush=True)
def copy_export(n):
 for sub in ['export/export.json','export/overrides.safetensors','summary.json']:
  a=R/'runs'/n/sub;b=R9/'runs'/n/sub
  if not a.exists():a,b=b,a
  if not b.exists():
   b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
   assert hashlib.sha256(a.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest()
fits=json.loads((R/'t1_sweep/manifest.json').read_text())['fits']
while True:
 for n,(p,f) in list(active.items()):
  if p.poll() is not None:
   if p.returncode and not exists(n,'.failed'):(Q/(n+'.failed')).write_text(json.dumps({'srun_exit':p.returncode}))
   f.close();del active[n]
 for cell in fits:
  n=cell['id'];loss=cell['loss'];node='node09' if loss=='mse' else 'node08'
  ready=(R/'t1_sweep'/('ready_'+loss+'.json')).exists()
  if not cell['reuse'] and ready and not any(exists(n,s) for s in ['.done','.failed','.claim']) and occupied(node)<=2:
   args=[TR,'--standalone','--nproc_per_node=2','experiments/dflash_phase2_20260913/t1_sweep/train.py','--config','experiments/dflash_phase2_20260913/configs/T1.json','--cell',n,'--loss',loss,'--anchors',str(cell['anchors']),'--examples',str(cell['examples']),'--epochs','3','--lr',str(cell['lr'])]
   if loss=='mse':args+=['--mse-cache','experiments/dflash_phase2_20260913/t1_sweep/mse_cache']
   launch(n,node,2,args)
 for cell in fits:
  n=cell['id']
  if not exists(n,'.done'):continue
  copy_export(n)
  for task in cell['tasks']:
   key=n+'_'+task
   if any(exists(key,s) for s in ['.done','.failed','.claim']):continue
   free=[x for x in ['node09','node08'] if occupied(x)<4 and not waiting_fit(x)]
   if free:launch(key,free[0],1,[PY,'experiments/dflash_phase2_20260913/evaluate.py','--config','experiments/dflash_phase2_20260913/configs/T1.json','--cell',n,'--task',task])
 (R/'t1_sweep/progress.json').write_text(json.dumps([{'cell':c['id'],'train_done':exists(c['id'],'.done'),'eval_done':[t for t in c['tasks'] if exists(c['id']+'_'+t,'.done')]} for c in fits],indent=2))
 time.sleep(15)
