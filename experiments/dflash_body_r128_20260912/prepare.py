import control as c
from launch import EXTRA
commands=[]
for d in ['math','kicad','nanocoder']:
 commands += [f'export SD_DOMAIN={d}',f'torchrun --standalone --nproc_per_node=2 train.py --kind body_r128 --tag check_{d} --epochs 1 --max-steps 2',f'python validate_body.py --tag check_{d}']
c.shell('bounded_train','\n'.join(commands),EXTRA)
for d in ['math','kicad','nanocoder']:
 c.shell('gate_'+d,f'export SD_DOMAIN={d}\npython evaluate.py --variant body --gate',EXTRA)
 c.shell('full_'+d,f'export SD_DOMAIN={d}\ntorchrun --standalone --nproc_per_node=2 train.py --kind body_r128 --tag {d} --epochs 4 --max-steps 2000 --snapshot-every 500\npython validate_body.py --tag {d}\npython evaluate.py --variant body --gate --final\npython eval_pair.py',EXTRA)
c.shell('collect','python collect.py',EXTRA)
c.sync();j=c.access()
try:
 print(c.c.remote("""from pathlib import Path
r=Path.cwd();p=r.parent/'dflash_joint_auf_20260911/setup'
for d in ['math','kicad','nanocoder']:
 for suffix in ['eval','train','references','gate_ids']:
  src=p/f'{d}_{suffix}.json';dst=r/'setup'/src.name;assert src.exists()
  if not dst.exists():dst.symlink_to(src)
print('INPUTS_READY')"""))
finally:c.c.ssh('scancel '+j)
