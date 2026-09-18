import control as c
from launch import EXTRA
from queue_remaining import submit
c.shell('prepare','python prepare.py',EXTRA)
c.shell('gate','torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check --epochs 1 --max-steps 2\npython evaluate.py --gate --variant native\npython evaluate.py --gate --variant mapped\npython gate.py',EXTRA)
c.shell('train','torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --epochs 4 --max-steps 2000',EXTRA)
c.shell('final_gate','python evaluate.py --gate --final --variant mapped',EXTRA)
for w in range(4):c.shell('eval_'+str(w),f'python run_eval.py --worker {w}',EXTRA)
c.shell('collect','python collect.py',EXTRA)
c.sync()
p=submit('prepare',0,15,[],'afterok');g=submit('gate',2,20,[p],'afterok');t=submit('train',2,45,[g],'afterok');f=submit('final_gate',1,15,[t],'afterok');es=[submit('eval_'+str(w),1,35,[f],'afterok') for w in range(4)];z=submit('collect',0,10,es,'afterok');print('FINALIZER',z)
