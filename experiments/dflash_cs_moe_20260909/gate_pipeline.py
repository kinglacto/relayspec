"""Wait for standalone completion; run bounded new-deployment gates only."""
import json,time,subprocess,shlex
from pathlib import Path
import control as c
import launch
from common import DOMAINS
R=Path(__file__).resolve().parent
def extra(mode,tag='check'):
 return launch.EXTRA+f'''\nexport PYTHONPATH={c.REMOTE}/setup/shared_runtime:{c.REMOTE}:{launch.P}/setup/safe_draft_runtime:{launch.P}
export SD_SERVE_MODE={mode}
export SD_EXPERT_BANK={c.REMOTE}/setup/triple_bank.pt
export SD_MIXTURE_CHECKPOINT={c.REMOTE}/exports/{tag}/{mode}/mixture.pt
export VLLM_WORKER_MULTIPROC_METHOD=spawn
'''
def wait(ids):
 while True:
  time.sleep(60)
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State')
  states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  print(states,flush=True)
  if any(s.split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'} for s in states.values()):c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(s=='COMPLETED' for s in states.values()):c.c.reconcile();return
def fetch(names):
 j=c.access()
 try:
  p=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cd '+c.REMOTE+' && tar -cf - '+shlex.join(names))],stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(R)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 finally:c.c.ssh('scancel '+j)
def main():
 ready=R.parent/'dflash_cs_awq_20260909/results/summary.json'
 while not ready.exists():time.sleep(30)
 assert json.loads(ready.read_text())['standalone_complete']
 old=json.loads((R.parent/'dflash_moe_deployment_20260909/setup/references.json').read_text())
 refs={d:old[d]['ar'] for d in ['math','kicad']};refs['cs']=json.loads((R.parent/'dflash_cs_awq_20260909/measurements/full_ar/ar.json').read_text())['rows']
 c.put(R/'setup/references.json',refs)
 c.sync();j=c.access()
 try:c.c.remote("import subprocess\nsubprocess.run(['/home/yashas.kotre/opsd/.venv/bin/python','prepare_bank.py'],check=True)")
 finally:c.c.ssh('scancel '+j)
 stages=[]
 for kind in ['router','scratch']:
  stage='check_'+kind;c.shell(stage,f'python check.py --bank triple --kind {kind}\ntorchrun --standalone --nproc_per_node=2 train.py --bank triple --kind {kind} --tag check --max-steps 2',launch.EXTRA);stages.append(stage)
 c.sync();ids=[c.c.submit(s,gpus=2,minutes=15) for s in stages];c.c.state('bounded_moe_training');wait(ids)
 for modes in [['ar','native','select','router'],['scratch']]:
  stages=[]
  for mode in modes:
   stage='serve_gate_'+mode;c.shell(stage,f'python serve_separate.py --mode {mode} --tag gate --count 2',extra(mode));stages.append(stage)
  c.sync();ids=[c.c.submit(s,gpus=1,minutes=20) for s in stages];c.c.state('bounded_two_engine_deployment');wait(ids)
 fetch(['measurements','validation','setup/triple_bank.pt','setup/bank_provenance.json','modules/check','exports/check'])
 data={m:json.loads((R/f'measurements/separate_{m}_gate/part0.json').read_text()) for m in ['ar','native','select','router','scratch']}
 assert all(x['complete'] and len(x['rows'])==9 for x in data.values());bad=[]
 for mode,x in data.items():
  for a,b in zip(data['ar']['rows'],x['rows']):
   if (a['domain'],a['group_id'],a['output_ids'],a['finish_reason'])!=(b['domain'],b['group_id'],b['output_ids'],b['finish_reason']):bad.append({'mode':mode,'domain':b['domain'],'group_id':b['group_id']})
 for row in data['ar']['rows']:
  ref={x['group_id']:x for x in refs[DOMAINS[row['domain']]]}[row['group_id']]
  if (ref['output_ids'],ref['finish_reason'])!=(row['output_ids'],row['finish_reason']):bad.append({'mode':'ar_vs_existing_reference','domain':row['domain'],'group_id':row['group_id']})
 c.put(R/'validation/deployment_gate.json',{'disagreements':bad,'exact_requests':36-len(bad),'manual_audit_pending':True})
 c.c.state('moe_gate_ready_for_manual_audit');assert not bad,bad
if __name__=='__main__':main()
