import json
import control as c
from launch import EXTRA,stage
from queue_remaining import submit
# Local manual audit must be backed by completed GPU gates before full training.
assert json.loads((c.R/'validation/manual_release.json').read_text())['passed']
c.shell('train_full','test -f setup/manual_release.json\ncp setup/manual_release.json validation/manual_release.json\ntorchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --epochs 4 --max-steps 6000 --snapshot-every 1500',EXTRA)
for i,policy in enumerate(['oracle','learned']):stage(policy,'pooled','gate',0,19510+i)
c.shell('trained_release','python validate.py trained',EXTRA)
full=[]
for i,policy in enumerate(['oracle','learned']):
 for rep in range(2):
  modes=['ar','pooled'] if rep==0 else ['pooled','ar']
  names=[stage(policy,mode,'full',rep,19520+i*8+rep*2+j) for j,mode in enumerate(modes)]
  full.append(c.shell(f'{policy}_repeat{rep}','\n'.join('bash setup/'+n+'.sh' for n in names),EXTRA))
c.shell('collect','python collect.py',EXTRA)
c.sync()
checks=[j['slurm_job_id'] for j in json.loads((c.R/'setup/jobs.json').read_text()) if j['stage']=='check_release'];assert len(checks)==1
t=submit('train_full',2,60,checks,'afterok')
gs=[submit(f'{policy}_pooled_gate_0',1,25,[t],'afterok') for policy in ['oracle','learned']]
v=submit('trained_release',0,10,gs,'afterok')
fs=[submit(n,1,180,[v],'afterok') for n in full]
f=submit('collect',0,20,fs,'afterok')
c.put(c.R/'setup/handoff.json',{'train':t,'final_gates':gs,'release':v,'evaluation':fs,'collect':f,'max_running_gpus':4,'router':'reused','new_evaluations':['pooled','AR'],'unchanged_workload':True,'completion_marker':'results/COMPLETE.json'})
print('ALL_REQUIRED_JOBS_QUEUED',f)
