"""Wait for completed standalone summaries, then run selected-bank checks.
Ends before scale: an audited validation/scale_release.json is required by run_full.
"""
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent
needed=[R.parent/'dflash_steering_20260909/results/summary.json',R.parent/'dflash_nanocoder_objectives_20260909/results/paired_uniform.json']
while not all(p.exists() for p in needed):time.sleep(600)
import control as c
from launch import stage
subprocess.run(['python3','prepare_bank.py'],cwd=R,check=True)
names=[stage(mode,'gate',12,18780+i,'equal_requests_0',revision='_v4' if mode=='mapped' else '') for i,mode in enumerate(['native','mapped'])]
c.sync();known={j['stage']:j['slurm_job_id'] for j in (json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else [])};c.c.reconcile()
ids=[known[n] if n in known else c.c.submit(n,minutes=30) for n in names]
while True:
 raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('SERVING_GATE',states,flush=True)
 if any(v[0].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for v in states.values()):c.c.reconcile();raise RuntimeError(states)
 if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):break
 time.sleep(120)
c.c.reconcile()
from fetch import fetch
fetch(['validation','measurements','setup'])
print('SERVING_GATE_READY_FOR_AUDIT',flush=True)
