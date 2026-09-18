"""Run only after explicit manual approval of the bounded deployment outputs."""
import json,time
from pathlib import Path
import control as c
import launch
from gate_pipeline import extra,fetch
R=Path(__file__).resolve().parent
def wait(ids,interval):
 cached={x['slurm_job_id']:x['status'] for x in json.loads((R.parents[1]/'turing_budget.json').read_text())['usage_records']}
 if all(cached.get(i)=='COMPLETED' for i in ids):return
 while True:
  time.sleep(interval)
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State')
  states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  print(states,flush=True)
  if any(s.split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'} for s in states.values()):c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(s=='COMPLETED' for s in states.values()):c.c.reconcile();return
def submit(stage,gpus,minutes):
 records=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
 matches=[x for x in records if x['stage']==stage]
 assert len(matches)<=1,'Resolve multiple attempts explicitly before resuming'
 return matches[0]['slurm_job_id'] if matches else c.c.submit(stage,gpus=gpus,minutes=minutes)
def audit(mode):
 fetch([f'measurements/separate_{mode}_full'])
 refs=json.loads((R/'setup/references.json').read_text());names=['math','kicad','cs'];bad=[];seen=set()
 for p in sorted((R/f'measurements/separate_{mode}_full').glob('part*.json')):
  obj=json.loads(p.read_text());assert obj['complete'] and len(obj['rows'])==96
  for row in obj['rows']:
   key=(row['domain'],row['group_id']);assert key not in seen;seen.add(key)
   ref={x['group_id']:x for x in refs[names[row['domain']]]}[row['group_id']]
   if (ref['output_ids'],ref['finish_reason'])!=(row['output_ids'],row['finish_reason']):bad.append({'domain':row['domain'],'group_id':row['group_id']})
 assert len(seen)==384
 c.put(R/f'validation/full_{mode}_agreement.json',{'passed':not bad,'count':384,'disagreements':bad})
 assert not bad,'Stop before further modes; raw disagreements retained: '+str(bad)
gate=json.loads((R/'validation/deployment_gate.json').read_text());assert not gate['disagreements'] and not gate['manual_audit_pending']
stages=[]
for kind in ['router','scratch']:
 stage='full_train_'+kind;c.shell(stage,f'torchrun --standalone --nproc_per_node=2 train.py --bank triple --kind {kind} --tag full',launch.EXTRA);stages.append(stage)
c.sync();ids=[submit(s,gpus=2,minutes=40) for s in stages];c.c.state('full_moe_training');wait(ids,300)
for mode in ['native','select','router','scratch']:
 proof=R/f'validation/full_{mode}_agreement.json'
 if proof.exists() and json.loads(proof.read_text())['passed']:continue
 stages=[]
 for worker in range(4):
  stage=f'full_serve_{mode}_{worker}';c.shell(stage,f'python serve_separate.py --mode {mode} --tag full --count 128 --worker {worker} --workers 4',extra(mode,'full'));stages.append(stage)
 c.sync();ids=[submit(s,gpus=1,minutes=30) for s in stages];c.c.state('full_serve_'+mode);wait(ids,300);audit(mode)
fetch(['measurements','validation','modules/full/router/final.pt','modules/full/router/summary.json','modules/full/router/routing.json','modules/full/scratch/final.pt','modules/full/scratch/summary.json','modules/full/scratch/routing.json','exports/full'])
import subprocess
subprocess.run(['python3',str(R/'collect.py')],check=True)
c.c.state('complete_report_pending_manual_review')
