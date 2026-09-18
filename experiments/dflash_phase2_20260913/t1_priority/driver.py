"""T1-only fitting on cached node08 data; four parallel task evals on node09."""
from pathlib import Path
import json,subprocess,time,shutil,hashlib
R=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');R9=Path('/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');Q=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/full_queue');PY='/home/yashas.kotre/opsd/.venv/bin/python';TR='/home/yashas.kotre/opsd/.venv/bin/torchrun';active={}
trials=[('T1_priority_mse_n4096_e3_lr1e3','mse',4096,3,.001,None),('T1_priority_auf_n4096_plus2_lr1e4','auf',4096,2,.0001,'T1_fivew_auf_n4096_a32'),('T1_priority_decay7_n4096_plus2_lr1e4','decay7',4096,2,.0001,'T1_fivew_decay7_n4096_a32'),('T1_priority_mse_n16384_e3_lr1e3','mse',16384,3,.001,None)]
trials = [('T1_priority_auf_n16384_e3_lr1e4','auf',16384,3,.0001,None)] + trials
def exists(name,suffix):return (Q/(name+suffix)).exists()
def launch(name,node,gpus,args):
 alloc=json.loads((R/'launch_state/allocations.json').read_text())[node]
 cmd=['srun','--jobid='+alloc,'--ntasks=1','--exact','--exclusive','--gres=gpu:'+str(gpus),'--cpus-per-task='+str(6*gpus),'--mem='+str(65*gpus)+'G','--chdir=/tmp/yashas.kotre/spec_decode','env','OMP_NUM_THREADS=4',PY,'experiments/dflash_phase2_20260913/launch_state/stage_runner.py',name,*args]
 f=(Q/(name+'.log')).open('ab',buffering=0);p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);active[name]=(p,f);(Q/(name+'.claim')).write_text(json.dumps({'pid':p.pid,'allocation':alloc,'node':node,'gpus':gpus,'command':cmd}));print('START',name,node,flush=True)
def occupied(node):
 n=0
 for f in Q.glob('T1_priority*.claim'):
  if not exists(f.stem,'.done') and not exists(f.stem,'.failed'):
   z=json.loads(f.read_text());n+=z['gpus'] if z['node']==node else 0
 if node=='node08' and not exists('T1_fivew_auf_n4096_a32_chat','.done'):n+=1
 return n
while True:
 for key,(p,f) in list(active.items()):
  if p.poll() is not None:
   if p.returncode and not exists(key,'.failed'):(Q/(key+'.failed')).write_text(json.dumps({'srun_exit':p.returncode}))
   f.close();del active[key]
 for name,loss,n,e,lr,parent in trials:
  if not any(exists(name,s) for s in ['.claim','.done','.failed']) and occupied('node08')<=2 and (R/'t1_priority'/('ready_'+loss+'.json')).exists():
   args=[TR,'--standalone','--nproc_per_node=2','experiments/dflash_phase2_20260913/t1_priority/train.py','--config','experiments/dflash_phase2_20260913/configs/T1.json','--cell',name,'--loss',loss,'--lr',str(lr),'--epochs',str(e),'--examples',str(n)]
   if parent:args+=['--initialize-from',parent]
   launch(name,'node08',2,args)
  if not exists(name,'.done'):continue
  for sub in ['export/export.json','export/overrides.safetensors','summary.json']:
   src=R/'runs'/name/sub;dst=R9/'runs'/name/sub
   if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest()
  for task in ['math','gsm','code','chat']:
   job=name+'_'+task
   if not any(exists(job,s) for s in ['.claim','.done','.failed']) and (occupied('node09')<4 or occupied('node08')<4):
    launch(job,'node09' if occupied('node09')<4 else 'node08',1,[PY,'experiments/dflash_phase2_20260913/evaluate.py','--config','experiments/dflash_phase2_20260913/configs/T1.json','--cell',name,'--task',task])
 (R/'t1_priority/progress.json').write_text(json.dumps({'trials':[{'cell':t[0],'train_done':exists(t[0],'.done'),'eval_done':[k for k in ['math','gsm','code','chat'] if exists(t[0]+'_'+k,'.done')]} for t in trials]},indent=2))
 time.sleep(15)
