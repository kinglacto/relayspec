"""Finite gated stages; at most four assistant GPUs; sparse progress polling."""
from pathlib import Path
import sys,json,time,subprocess
import control as c
from launch import EXTRA
R=Path(__file__).resolve().parent

def submit(stages,minutes):
 for name,cmd,gpus in stages:c.shell(name,cmd,EXTRA)
 c.sync();c.c.reconcile();return [c.c.submit(n,gpus=g,minutes=minutes) for n,cmd,g in stages]
def wait(ids,interval=300):
 while True:
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:(a[1],a[2]) for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  print('JOBS',states,flush=True)
  if any(v[0].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'} for v in states.values()):c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):c.c.reconcile();return
  time.sleep(interval)
def main():
 phase=sys.argv[1]
 if phase=='gate':
  assert json.loads((R/'validation/compatibility.json').read_text())['passed']
  assert not json.loads((R/'setup/data_contract.json').read_text())['manual_data_gate_pending']
  stages=[('gate_ar','python probe.py --mode ar\npython evaluate_variants.py --variant ar --tag gate --count 4 --cap 2048',1),('gate_native','python probe.py --mode native\npython evaluate_variants.py --variant native --tag gate --count 4 --cap 2048',1),('gate_fit','python generate.py --tag check_native --count 32 --cap 4096\npython capture.py --tag check_native\npython capture_causality.py\npython check.py --kind fusion_r56\npython evaluate_variants.py --variant fusion_r56 --model-tag check_r3 --tag gate --count 4 --cap 2048',1)]
  ids=submit(stages,20);wait(ids,180)
 elif phase=='full':
  assert json.loads((R/'validation/scale_gate.json').read_text())['passed']
  # The bounded32 collection has the identical full training contract.
  stages=[]
  for i in range(4):
   cmd='python reuse_gate.py\n' if i==0 else ''
   # Reuse happens before submission via a separate local CPU grant below.
   stages.append((f'full_generate_{i}',f'python generate.py --tag full --worker {i} --workers 4',1))
  grant=c.access()
  try:c.c.remote("import runpy\nrunpy.run_path('reuse_gate.py',run_name='__main__')")
  finally:c.c.ssh('scancel '+grant)
  ids=submit(stages,90);wait(ids,600)
  ids=submit([(f'full_capture_{i}',f'python capture.py --tag full --worker {i} --workers 4',1) for i in range(4)],30);wait(ids,180)
  ids=submit([('full_train','python validate_collection.py --tag full --count 4096\ntorchrun --standalone --nproc_per_node=2 train.py --tag full --kind fusion_r56',2)],30);wait(ids,300)
  ids=submit([('full_ar_0','python evaluate_variants.py --variant ar --tag full --worker 0 --workers 2',1),('full_ar_1','python evaluate_variants.py --variant ar --tag full --worker 1 --workers 2',1),('full_native','python evaluate_variants.py --variant native --tag full',1),('full_mapped','python evaluate_variants.py --variant fusion_r56 --tag full',1)],60);wait(ids,600)
  print('FULL_GPU_WORK_COMPLETE',flush=True)
 else:raise ValueError(phase)
if __name__=='__main__':main()
