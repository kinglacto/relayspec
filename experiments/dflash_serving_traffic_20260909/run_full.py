"""Paired native/adapted trials, one GPU per trial, four reserved GPUs maximum."""
import json,time
from pathlib import Path
import control as c
from launch import stage,EXTRA
R=Path(__file__).resolve().parent
assert json.loads((R/'validation/scale_release.json').read_text())['passed']
names=[]
for i,(profile,rep) in enumerate((p,r) for p in ['equal_requests','kicad_light','math_rust'] for r in range(2)):
 trial=f'{profile}_{rep}';modes=['native','mapped'] if rep==0 else ['mapped','native']
 children=[stage(mode,'full',12,18800+2*i+j,trial) for j,mode in enumerate(modes)]
 name='pair_'+trial;c.shell(name,'\n'.join('bash setup/'+s+'.sh' for s in children),EXTRA);names.append(name)
c.sync();known={j['stage']:j['slurm_job_id'] for j in json.loads((R/'setup/jobs.json').read_text())};pending=names.copy();running={}
while pending or running:
 c.c.reconcile()
 while pending and len(running)<4:
  budget=json.loads((R.parents[1]/'turing_budget.json').read_text());name=pending[0]
  if name not in known and sum(x['gpu_count'] for x in budget['active_reservations'])>=4:break
  pending.pop(0);jid=known[name] if name in known else c.c.submit(name,minutes=60);running[jid]=name
 released=False
 if running:
  raw=c.c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in running};print('TRAFFIC',states,flush=True)
  for jid,v in states.items():
   if v[0]=='COMPLETED':del running[jid];released=True
   elif v[0].split()[0] in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL']:raise RuntimeError((running[jid],v))
 if pending and released:continue
 if pending or running:time.sleep(600)
c.c.reconcile();print('TRAFFIC_COMPLETE',flush=True)
