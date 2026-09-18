import control as c
from launch import EXTRA
from queue_remaining import submit
c.shell('release_retry','python gate.py',EXTRA)
c.shell('train_retry','torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --epochs 4 --max-steps 2000',EXTRA)
c.shell('final_gate_retry','python evaluate.py --gate --final --variant mapped',EXTRA)
for w in range(4):c.shell('eval_retry_'+str(w),f'python run_eval.py --worker {w}',EXTRA)
c.shell('collect_retry','python collect.py',EXTRA)
c.sync();p=submit('release_retry',0,10,[],'afterok');t=submit('train_retry',2,45,[p],'afterok');f=submit('final_gate_retry',1,15,[t],'afterok');es=[submit('eval_retry_'+str(w),1,35,[f],'afterok') for w in range(4)];submit('collect_retry',0,10,es,'afterok')
