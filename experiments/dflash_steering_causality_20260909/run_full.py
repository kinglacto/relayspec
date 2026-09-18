"""Run the two released causal probes and collect their complete readouts."""
from pathlib import Path
import json,time,subprocess
import control as c
from launch import EXTRA
R=Path(__file__).resolve().parent
assert json.loads((R/'validation/scale_release.json').read_text())['passed']
names=[c.shell('full_'+d,'SD_DOMAIN='+d+' python probe.py',EXTRA) for d in ['math','kicad']]
c.sync();c.c.reconcile()
known={j['stage']:j['slurm_job_id'] for j in json.loads((R/'setup/jobs.json').read_text())}
ids=[known[n] if n in known else c.c.submit(n,minutes=20) for n in names]
while True:
 raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
 states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
 print('CAUSAL_FULL',states,flush=True)
 if any(v[0].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for v in states.values()):c.c.reconcile();raise RuntimeError(states)
 if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):break
 time.sleep(120)
c.c.reconcile()
from fetch import fetch
fetch(['results','validation','setup'])
for program,args in [('audit.py',['--full']),('collect.py',[]),('plot.py',[]),('report.py',[])]:
 subprocess.run(['python3',program,*args],cwd=R,check=True,stdout=subprocess.DEVNULL)
print('CAUSAL_FULL_COMPLETE',flush=True)
