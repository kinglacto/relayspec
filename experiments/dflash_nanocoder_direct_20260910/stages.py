"""Materialize finite recipes; submission is controlled after each audited gate."""
import control as c
from launch import EXTRA
ARCHES=['linear56','full','mlp56'];OBJECTIVES=['ce','mse','ce_mse']
def recipes():
 for w in range(4):c.shell('teacher_full_'+str(w),f'python capture.py --worker {w} --workers 4',EXTRA)
 for arch in ARCHES:
  c.shell('deploy_gate_'+arch,f'python evaluate.py --variant gate_{arch} --gate --count 128',EXTRA)
 for arch in ARCHES:
  for obj in OBJECTIVES:
   name=f'{arch}_{obj}';c.shell('train_'+name,f'torchrun --standalone --nproc_per_node=2 train.py --arch {arch} --objective {obj}',EXTRA)
 variants=['native','auf']+[f'{a}_{o}' for a in ARCHES for o in OBJECTIVES]
 for w in range(4):
  # Each worker retains the same prompt stratum and rotates model order.
  offset=(3*w)%len(variants);order=variants[offset:]+variants[:offset]
  commands='\n'.join(f'python evaluate.py --variant {v} --worker {w} --workers 4' for v in order)
  c.shell('eval_'+str(w),commands,EXTRA)
if __name__=='__main__':recipes()
