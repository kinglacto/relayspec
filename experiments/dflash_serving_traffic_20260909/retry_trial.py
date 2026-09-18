"""Complete the paired Math/Rust timing with bounded workload warmup."""
import json,time
from pathlib import Path
import control as c
import launch
R=Path(__file__).resolve().parent
launch.EXTRA+='\nexport SD_WARMUP_MAX_ATTEMPTS=5'
children=[launch.stage(m,'full',12,18830+i,'math_rust_1',revision='_steady') for i,m in enumerate(['mapped','native'])]
name=c.shell('pair_math_rust_1_steady','\n'.join('bash setup/'+n+'.sh' for n in children),launch.EXTRA)
c.sync();jid=c.c.submit(name,minutes=30)
while True:
 raw=c.c.ssh('sacct -n -P -j '+jid+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0]==jid};print('TRAFFIC_FINAL',states,flush=True)
 state=states.get(jid,[''])[0].split()[0:1]
 if state==['COMPLETED']:break
 if state and state[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL']:c.c.reconcile();raise RuntimeError(states)
 time.sleep(300)
c.c.reconcile()
from fetch import fetch
fetch(['measurements','validation','setup'])
import subprocess
for program in ['collect.py','report.py']:subprocess.run(['python3',program],cwd=R,check=True,stdout=subprocess.DEVNULL)
print('TRAFFIC_COMPLETE',flush=True)
