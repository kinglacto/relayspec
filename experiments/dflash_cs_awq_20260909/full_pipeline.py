"""Run standalone only. MoE remains pending the explicit deployment-format choice."""
import json,time,subprocess,shlex
from pathlib import Path
import control as c
import launch
R=Path(__file__).resolve().parent
def wait(ids,interval):
 while True:
  time.sleep(interval)
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
  states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  print(states,flush=True)
  if any(s.split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'} for s in states.values()):
   c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(s=='COMPLETED' for s in states.values()):c.c.reconcile();return
def group(phase,program,minutes,interval):
 stages=[]
 for i in range(4):
  stage=f'{phase}_{i}';c.shell(stage,f'python {program} --tag full --worker {i} --workers 4',launch.EXTRA);stages.append(stage)
 c.sync();ids=[c.c.submit(s,gpus=1,minutes=minutes) for s in stages]
 c.c.state(phase);wait(ids,interval)
def fetch():
 j=c.access()
 try:
  names=['measurements','modules/full/fusion_r56/final.pt','modules/full/fusion_r56/summary.json','validation','rollouts/full']
  p=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cd '+c.REMOTE+' && tar -cf - '+shlex.join(names))],stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(R)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 finally:c.c.ssh('scancel '+j)
for file in ['validation/probe_comparison.json','validation/mapped_gate_comparison.json']:
 j=json.loads((R/file).read_text());assert not j['disagreements'] and not j['manual_audit_pending']
assert not json.loads((R/'setup/data_contract.json').read_text())['manual_data_gate_pending']
group('full_generation','generate.py',90,600)
group('full_capture','capture.py',30,180)
stage='full_training'
c.shell(stage,'python validate_collection.py --tag full --count 4096\ntorchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full',launch.EXTRA)
c.sync();jid=c.c.submit(stage,gpus=2,minutes=30);c.c.state(stage);wait([jid],240)
stages=[]
for v in ['ar','native','fusion_r56']:
 stage='full_eval_'+v;c.shell(stage,f'python evaluate_variants.py --variant {v} --tag full --count 128 --cap 2048',launch.EXTRA);stages.append(stage)
c.sync();ids=[c.c.submit(s,gpus=1,minutes=40) for s in stages];c.c.state('full_evaluation');wait(ids,300)
fetch()
subprocess.run(['python3',str(R/'collect.py')],check=True)
c.c.state('standalone_complete_moe_format_choice_pending')
