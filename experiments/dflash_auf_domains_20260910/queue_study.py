"""Submit only after a human-reviewed validation gate; finite Slurm dependency chain."""
import control as c,json
from pathlib import Path
from queue_remaining import submit
from sync_support import sync,upload
r=Path('.').resolve()
# The caller must first retrieve and review all gate artifacts.
ready=json.loads((r/'validation/ready.json').read_text());assert ready['passed']
c.sync()
gates=ready['jobs'];tr={}
raw=c.c.ssh('sacct -n -P -j '+','.join(gates)+' --format=JobID,State')
states={line.split('|')[0]:line.split('|')[1] for line in raw.splitlines() if '|' in line}
assert all(states.get(j)=='COMPLETED' for j in gates)
for d in ['math','kicad']:tr[d]=c.c.submit('train_'+d,gpus=2,minutes=30 if d=='math' else 60)
ev=[];parents=list(tr.values())
for d in ['math','kicad']:
 current=[submit(f'eval_{d}_n4_{w}',1,30 if d=='math' else 90,parents,'afterok') for w in range(4)]
 ev.extend(current);parents=current
f=submit('finalize',0,15,ev,'afterok')
c.c.write(r/'setup/queue_handoff.json',{'training':tr,'evaluation':ev,'finalize':f,'gates':gates,'maximum_running_gpus':4,'no_rollout_generation':True,'remote_root':c.REMOTE,'completion_marker':'results/COMPLETE.json'})
j=c.access()
try:
 sync(c.c,r,c.REMOTE);upload(c.c,r,[r/'README.md',r/'validation/ready.json'])
finally:c.c.ssh('scancel '+j)
print(c.c.ssh('squeue -h -j '+','.join([*tr.values(),*ev,f])+' -o "%i|%T|%R|%E"'))
