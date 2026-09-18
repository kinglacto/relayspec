import control as c
from launch import EXTRA
c.shell('pca','python pca.py',EXTRA)
for d in ['math','kicad','nanocoder']:
 for k in ['maps_r28','maps_r56','maps_r128']:
  env=f'export SD_DOMAIN={d} SD_KIND={k}\n'
  c.shell('check_'+d+'_'+k,env+f'torchrun --standalone --nproc_per_node=2 train.py --kind {k} --tag check_fast_{d} --output-tag check_{d}_{k} --epochs 1 --max-steps 2\npython validate.py --tag check_{d}_{k} --kind {k}\npython evaluate.py --variant adapted --gate',EXTRA)
  c.shell('full_'+d+'_'+k,env+f'torchrun --standalone --nproc_per_node=2 train.py --kind {k} --tag {d} --output-tag {d}_{k} --epochs 4 --max-steps 2000 --snapshot-every 500\npython validate.py --tag {d}_{k} --kind {k}\npython evaluate.py --variant adapted --gate --final\npython eval_pair.py',EXTRA)
c.shell('collect','python collect.py',EXTRA);c.sync();j=c.access()
try:
 print(c.c.remote("""from pathlib import Path
r=Path.cwd();src=r.parent/'dflash_auf512_20260912'
for d in ['math','kicad','nanocoder']:
 for suf in ['train','eval','references','gate_ids']:
  a=src/'setup'/f'{d}_{suf}.json';b=r/'setup'/a.name;assert a.exists()
  if not b.exists():b.symlink_to(a)
 for tag in [d,'check_fast_'+d]:
  a=src/'features'/tag;b=r/'features'/tag;b.parent.mkdir(exist_ok=True)
  if not b.exists():b.symlink_to(a)
print('LINKS_READY')"""))
finally:c.c.ssh('scancel '+j)
