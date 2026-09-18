import control as c
from launch import EXTRA
stages=[('gate_probe','python prepare_remote.py\npython capture.py --tag probe_gate\npython probe.py --gate',1),('gate_long','export SD_LONG=1\npython generate.py --gate\npython capture.py --tag long_gate\npython capture_causality.py',1)]
for n,cmd,g in stages:c.shell(n,cmd,EXTRA)
c.sync();ids=[c.c.submit(n,gpus=g,minutes=20) for n,cmd,g in stages]
# Controller's sparse wait does not block user input.
import time
while True:
 raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for l in raw.splitlines() if (a:=l.split('|'))[0] in ids};print(states,flush=True)
 if any(v[0].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'} for v in states.values()):raise RuntimeError(states)
 if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):break
 time.sleep(180)
c.c.reconcile();print('GATES_DONE',flush=True)
