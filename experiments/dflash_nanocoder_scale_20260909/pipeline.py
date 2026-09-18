import control as c
from launch import EXTRA
from pathlib import Path
import json,time
R=Path(__file__).resolve().parent
def launch(stages,minutes):
 for n,cmd,g in stages:c.shell(n,cmd,EXTRA)
 c.sync();known={x['stage']:x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text())}
 return [known[n] if n in known else c.c.submit(n,gpus=g,minutes=minutes) for n,cmd,g in stages]
def wait(ids,interval):
 while True:
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print(states,flush=True)
  if any(v[0].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'} for v in states.values()):c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):c.c.reconcile();return
  time.sleep(interval)
def resume_generation():
 records=json.loads((R/'setup/jobs.json').read_text());known={x['stage']:x['slurm_job_id'] for x in records}
 ids=[known['generate_'+str(i)] for i in range(3)]
 for i in range(3):c.shell(f'generate_3_part_{i}',f'python generate.py --worker 3 --workers 4 --subworker {i} --subworkers 3',EXTRA)
 c.sync();pending=[]
 for i in range(3):
  name=f'generate_3_part_{i}'
  if name in known:ids.append(known[name])
  else:pending.append(name)
 while True:
  c.c.reconcile();b=json.loads((R.parents[1]/'turing_budget.json').read_text())
  while pending and sum(x['gpu_count'] for x in b['active_reservations'])<4:
   ids.append(c.c.submit(pending.pop(0),gpus=1,minutes=45));b=json.loads((R.parents[1]/'turing_budget.json').read_text())
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('GENERATION',states,'unsubmitted',pending,flush=True)
  if any(v[0].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'} for v in states.values()):raise RuntimeError(states)
  if not pending and len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):c.c.reconcile();return
  time.sleep(600)
def main():
 assert json.loads((R/'validation/scale_gate.json').read_text())['passed']
 # Preserve the exact gated collection and avoid decoding the same examples twice.
 j=c.access()
 try:c.c.remote("import runpy;runpy.run_path('import_gate.py',run_name='__main__')")
 finally:c.c.ssh('scancel '+j)
 resume_generation()
 ids=launch([(f'capture_{i}',f'export SD_LONG=1\npython capture.py --tag expanded --worker {i} --workers 3',1) for i in range(3)],30);wait(ids,180)
 ids=launch([('validate_collection','python validate_collection.py --tag expanded --count 18016\npython audit_rollouts.py',1)],10);wait(ids,120)
 ids=launch([('train_control','torchrun --standalone --nproc_per_node=2 train.py --tag original --output-tag control --count 4096 --kind fusion_r56',2),('train_long','torchrun --standalone --nproc_per_node=2 train.py --tag expanded --output-tag long --count 4096 --kind fusion_r56',2)],30);wait(ids,300)
 ids=launch([('train_scale','python validate_collection.py --tag expanded --count 18016\ntorchrun --standalone --nproc_per_node=2 train.py --tag expanded --output-tag scale --count 18016 --kind fusion_r56',2)],45);wait(ids,300)
 stages=[(f'eval_{tag}',f'python evaluate_variants.py --variant fusion_r56 --model-tag {tag} --tag {tag}',1) for tag in ['control','long','scale']]
 stages.append(('eval_native','python evaluate_variants.py --variant native --tag matched',1));ids=launch(stages,30);wait(ids,300)
 ids=launch([('eval_initial','python evaluate_variants.py --variant fusion_r56 --model-tag initial --tag initial',1),('probe_scaled', 'python probe.py --checkpoint control\npython probe.py --checkpoint long\npython probe.py --checkpoint scale',1)],20);wait(ids,180)
 print('FULL_COMPLETE',flush=True)
if __name__=='__main__':main()
