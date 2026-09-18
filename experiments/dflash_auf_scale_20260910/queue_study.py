"""Finite four-GPU Slurm chain; two checkpoint evaluations per domain only."""
import control as c,json
from pathlib import Path
from queue_remaining import submit
r=Path('.').resolve()
c.sync()
j=c.access()
try:
 proof=json.loads(c.c.remote("from pathlib import Path\nprint(Path('validation/snapshots.json').read_text())"));assert proof['passed']
 c.c.write(r/'validation/snapshots.json',proof)
finally:c.c.ssh('scancel '+j)
train={d:c.c.submit('train_'+d,gpus=2,minutes=30 if d=='math' else 60) for d in ['math','kicad']}
evals=[];parents=list(train.values())
for d in ['math','kicad']:
 jobs=[submit(f'eval_{d}_{w}',1,30 if d=='math' else 90,parents,'afterok') for w in range(4)]
 evals+=jobs;parents=jobs
f=submit('finalize',0,15,evals,'afterok')
c.c.write(r/'setup/queue_handoff.json',{'training':train,'evaluation':evals,'finalize':f,'maximum_running_gpus':4,'saved_example_counts':[4000,8000,12000,16000],'evaluated_example_counts':[8000,16000],'unique_cached_examples':4096,'training_response_cap':4096,'no_new_rollout_generation':True,'remote_root':c.REMOTE,'completion_marker':'results/COMPLETE.json'})
c.sync()
print(c.c.ssh('squeue -h -j '+','.join([*train.values(),*evals,f])+' -o "%i|%T|%R"'))
