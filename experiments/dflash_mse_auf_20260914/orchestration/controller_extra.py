"""Login-side detached coordinator. Only own node08/node09 spec_decode trees."""
import argparse,fcntl,json,os,shutil,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
BASE=Path('/scratch/node08/yashas.kotre/spec_decode');SOURCE=Path('/scratch/node08/yashas.kotre/spec_decode')
REL=Path('experiments/dflash_mse_auf_20260914');R=BASE/REL
CONTROL=Path('/home/yashas.kotre/spec_decode/mse_auf_control_node08');CONTROL.mkdir(exist_ok=True)
lock=(CONTROL/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
active={};limit=1

def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def ready_tasks():
 fits=json.loads((R/'orchestration/queue_node08.json').read_text())['fits'];tasks=[]
 for f in fits:
  if f['selection_status']!='defined':continue
  for epoch in (1,2,3):
   src=SOURCE/REL/'runs'/f['id']/f'epoch{epoch}';dst=R/'runs'/f['id']/f'epoch{epoch}'
   if not (src/'summary.json').is_file():continue
   if not (dst/'summary.json').is_file():
    # Source writes summary last, after atomic export completion.
    dst.mkdir(parents=True,exist_ok=True)
    shutil.copytree(src/'export',dst/'export',dirs_exist_ok=True)
    shutil.copy2(src/'summary.json',dst/'summary.json')
   receipt=R/'validation'/f"{f['id']}_epoch{epoch}.json"
   released=receipt.is_file() and json.loads(receipt.read_text()).get('passed')
   gate_paths=[R/'validation_eval'/f"{f['id']}_epoch{epoch}_{t}_part0.json" for t in ['chat','code','math','gsm']]
   if not released and all(p.exists() and json.loads(p.read_text()).get('complete') for p in gate_paths):
    key=f"{f['id']}_epoch{epoch}_diagnose"
    output=R/'validation'/f"{f['id']}_epoch{epoch}_disagreements.json"
    state=CONTROL/(key+'.json')
    failed=state.exists() and json.loads(state.read_text()).get('returncode') not in (None,0)
    if not output.exists() and not failed and key not in active:tasks.append((key,f['id'],epoch,'diagnose',False))
   for task in ['chat','code','math','gsm']:
    mode='full' if released else 'gate'
    key=f"{f['id']}_epoch{epoch}_{task}_{mode}"
    result=R/('measurements' if released else 'validation_eval')/f"{f['id']}_epoch{epoch}_{task}_part0.json"
    state=CONTROL/(key+'.json')
    if state.exists() and json.loads(state.read_text()).get('returncode') not in (None,0):continue
    if result.exists() and json.loads(result.read_text()).get('complete'):continue
    if key not in active:tasks.append((key,f['id'],epoch,task,released))
 return tasks

while True:
 status=subprocess.check_output(['squeue','-h','-j',a.job,'-o','%T'],text=True).strip()
 if not status:write(CONTROL/'terminal.json',{'job':a.job,'time':time.time(),'reason':'allocation terminal'});break
 for key,(proc,log) in list(active.items()):
  rc=proc.poll()
  if rc is not None:
   log.close();write(CONTROL/(key+'.json'),{'returncode':rc,'finished':time.time(),'job':a.job});del active[key]
 if status=='RUNNING':
  for key,cell,epoch,task,released in ready_tasks()[:max(0,limit-len(active))]:
   cmd=['srun','--jobid='+a.job,'--ntasks=1','--exact','--exclusive','--gres=gpu:1','--cpus-per-task=6','--mem=65G','--chdir=/tmp/yashas.kotre/spec_decode','env','OMP_NUM_THREADS=4']
   root='/tmp/yashas.kotre/spec_decode'
   cmd += [k+'='+root+'/.cache/'+sub for k,sub in [('HF_HOME','huggingface'),('XDG_CACHE_HOME',''),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','torchinductor'),('CUDA_CACHE_PATH','cuda')]]
   cmd += ['PYTHONPATH='+root+'/experiments/dflash_phase2_20260913/worker_bootstrap:'+root+'/experiments/dflash_phase2_20260913','timeout','2400','/home/yashas.kotre/opsd/.venv/bin/python',str(REL/'evaluate.py'),'--config','experiments/dflash_phase2_20260913/configs/T1.json','--cell',cell,'--epoch',str(epoch),'--task',task]
   if task=='diagnose':
    cmd=cmd[:cmd.index(str(REL/'evaluate.py'))]+[str(REL/'orchestration/diagnose.py'),'--cell',cell,'--epoch',str(epoch)]
   elif not released:cmd += ['--preflight']
   log=(CONTROL/(key+'.log')).open('ab',buffering=0)
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   active[key]=(proc,log);write(CONTROL/(key+'.json'),{'pid':proc.pid,'command':cmd,'started':time.time(),'job':a.job})
 if not active:
  expected=[R/'measurements'/f"{f['id']}_epoch{epoch}_{task}_part0.json" for f in json.loads((R/'orchestration/queue_node08.json').read_text())['fits'] for epoch in (1,2,3) for task in ['math','gsm','code','chat']]
  if expected and all(p.exists() and json.loads(p.read_text()).get('complete') and len(json.loads(p.read_text())['rows'])==128 for p in expected):
   write(CONTROL/'completed.json',{'job':a.job,'cohorts':len(expected),'time':time.time(),'reason':'All assigned full cohorts complete; release allocation'})
   subprocess.run(['scancel',a.job],check=True);break
 write(CONTROL/'status.json',{'job':a.job,'scheduler':status,'active':list(active),'time':time.time()})
 time.sleep(10)
