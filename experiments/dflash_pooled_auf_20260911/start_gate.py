import control as c
from launch import EXTRA,stage
from queue_remaining import submit
c.shell('prepare','python prepare.py',EXTRA)
c.shell('train_check','torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check --epochs 1 --max-steps 6 --snapshot-every 6',EXTRA)
for i,policy in enumerate(['oracle','learned']):
 for j,mode in enumerate(['pooled','ar']):stage(policy,mode,'gate',0,19500+2*i+j,True)
c.sync()
p=submit('prepare',0,15,[],'afterok')
t=submit('train_check',2,15,[p],'afterok')
g=[submit(f'{policy}_{mode}_gate_0_check',1,25,[t],'afterok') for policy in ['oracle','learned'] for mode in ['pooled','ar']]
print('BOUNDED_GATES',g)
