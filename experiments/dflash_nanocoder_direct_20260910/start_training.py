"""Submit two fixed two-GPU training batches only after the full-cache audit."""
import control as c
from launch import EXTRA
BATCHES=[['linear56_mse','full_mse','mlp56_mse','linear56_ce','full_ce'],['linear56_ce_mse','full_ce_mse','mlp56_ce','mlp56_ce_mse']]
for worker,names in enumerate(BATCHES):
 commands=[]
 for name in names:
  arch,obj=name.split('_',1);commands.append(f'torchrun --standalone --nproc_per_node=2 train.py --arch {arch} --objective {obj}')
 c.shell('train_batch_'+str(worker),'\n'.join(commands),EXTRA)
c.sync()
j=c.access()
try:
 print(c.c.remote("import subprocess\nsubprocess.run(['/home/yashas.kotre/opsd/.venv/bin/python','audit_data.py'],check=True)"))
finally:c.c.ssh('scancel '+j)
for w in range(2):c.c.submit('train_batch_'+str(w),gpus=2,minutes=180)
