"""Start bounded causal checks when two serving GPU slots are released."""
from pathlib import Path
import json,time
R=Path(__file__).resolve().parent
while sum(x['gpu_count'] for x in json.loads((R.parents[1]/'turing_budget.json').read_text())['active_reservations'])>2:time.sleep(60)
import control as c
from launch import EXTRA
names=[c.shell('gate_'+d,'SD_DOMAIN='+d+' python probe.py --gate',EXTRA) for d in ['math','kicad']]
c.sync();c.c.reconcile();known={j['stage']:j['slurm_job_id'] for j in (json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else [])}
ids=[known[n] if n in known else c.c.submit(n,minutes=20) for n in names]
while True:
 raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('CAUSAL_GATE',states,flush=True)
 if any(v[0].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for v in states.values()):c.c.reconcile();raise RuntimeError(states)
 if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):break
 time.sleep(120)
c.c.reconcile()
from fetch import fetch
fetch(['validation','setup'])
print('CAUSAL_GATE_READY_FOR_AUDIT',flush=True)
