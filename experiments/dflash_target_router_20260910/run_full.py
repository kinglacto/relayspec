"""Three paired policies per physical GPU; reverse order in second repetition."""
from pathlib import Path
import json,time,subprocess
import control as c
from launch import stage,EXTRA
R=Path(__file__).resolve().parent
assert json.loads((R/'validation/scale_release.json').read_text())['passed']
names=[]
for rep in range(2):
 modes=[('native','learned'),('mapped','learned'),('mapped','oracle')]
 if rep:modes.reverse()
 children=[stage(m,p,'full',rep,18920+rep*4+i) for i,(m,p) in enumerate(modes)]
 names.append(c.shell(f'paired_trial{rep}','python snapshot_runtime.py\n'+'\n'.join('bash setup/'+s+'.sh' for s in children),EXTRA))
c.sync();ids=[c.c.submit(n,minutes=75) for n in names]
while True:
 raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('TARGET_ROUTER',states,flush=True)
 if any(v[0].split()[0] in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'] for v in states.values()):c.c.reconcile();raise RuntimeError(states)
 if len(states)==2 and all(v[0]=='COMPLETED' for v in states.values()):break
 time.sleep(1200)
c.c.reconcile()
from fetch import fetch
fetch(['measurements','validation','setup'])
for program in ['collect.py','report.py']:subprocess.run(['python3',program],cwd=R,check=True,stdout=subprocess.DEVNULL)
print('TARGET_ROUTER_COMPLETE',flush=True)
