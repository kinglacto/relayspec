import control as c
from launch import EXTRA
from pathlib import Path
import json
R=Path(__file__).resolve().parent
pairs=[('math','auf'),('math','ce'),('kicad','auf'),('nanocoder','auf'),('kicad','ce'),('nanocoder','ce')]
gate=[]
for d,o in pairs:
 tag='check_'+d+'_'+o
 gate += [f'export SD_DOMAIN={d} SD_OBJECTIVE={o}',f'torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_{d} --output-tag {tag} --epochs 1 --max-steps 2',f'python validate_maps.py --tag {tag}']
c.shell('bounded_train','\n'.join(gate),EXTRA)
for d,o in pairs:
 c.shell('gate_'+d+'_'+o,f'export SD_DOMAIN={d} SD_OBJECTIVE={o}\npython evaluate.py --gate --variant maps',EXTRA)
 c.shell('full_'+d+'_'+o,f'''export SD_DOMAIN={d} SD_OBJECTIVE={o}
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag {d} --output-tag {d}_{o} --epochs 4 --max-steps 2000 --snapshot-every 500
python validate_maps.py --tag {d}_{o}
python evaluate.py --gate --final --variant maps
python eval_pair.py''',EXTRA)
c.sync()
lease=c.access()
c.c.remote('''from pathlib import Path
import json
r=Path.cwd();prev=r.parent/'dflash_joint_auf_20260911'
for d in ['math','kicad','nanocoder']:
 for suffix in ['eval','train','references']:
  p=r/'setup'/f'{d}_{suffix}.json';source=prev/'setup'/p.name
  assert source.exists(),source
  if not p.exists():p.symlink_to(source)
 for tag in [d,'check_'+d]:assert (r.parent/'dflash_auf_followup_20260911/features'/tag).exists(),tag
print('INPUTS_READY')''')

c.c.ssh('scancel '+lease)
