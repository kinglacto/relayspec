import control as c
from launch import EXTRA
from pathlib import Path
R=Path(__file__).resolve().parent
kinds=['maps_full','fusion_delta','body_r128'];domains=['math','kicad','nanocoder']
c.shell('prepare_cases','python prepare_cases.py',EXTRA)
for d in domains:
 for k in kinds:
  env=f'export SD_DOMAIN={d} SD_KIND={k}\n'
  c.shell('check_'+d+'_'+k,env+f'torchrun --standalone --nproc_per_node=2 train.py --kind {k} --tag check_{d} --output-tag check_{d}_{k} --epochs 1 --max-steps 2\npython validate.py --tag check_{d}_{k} --kind {k}\npython evaluate.py --variant adapted --gate',EXTRA)
  c.shell('full_'+d+'_'+k,env+f'torchrun --standalone --nproc_per_node=2 train.py --kind {k} --tag {d} --output-tag {d}_{k} --epochs 4 --max-steps 2000 --snapshot-every 500\npython validate.py --tag {d}_{k} --kind {k}\npython evaluate.py --variant adapted --gate --final\npython eval_pair.py',EXTRA)
c.sync();j=c.access()
try:
 print(c.c.remote("""from pathlib import Path
r=Path.cwd();p=r.parent/'dflash_joint_auf_20260911/setup'
for d in ['math','kicad','nanocoder']:
 for suf in ['train','eval','references','gate_ids']:
  a=p/f'{d}_{suf}.json';b=r/'setup'/a.name;assert a.exists()
  if not b.exists():b.symlink_to(a)
 a=r.parent/'dflash_auf_followup_20260911/features'/d;b=r/'features'/d;assert a.exists();b.parent.mkdir(exist_ok=True)
 if not b.exists():b.symlink_to(a)
print('INPUTS_READY')"""))
finally:c.c.ssh('scancel '+j)
