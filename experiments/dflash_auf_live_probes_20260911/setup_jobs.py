from launch import *
import shlex
bootstrap='''python - <<'END'
from pathlib import Path
import shutil
r=Path('.');p=r.parent/'dflash_auf_followup_20260911'
for d in ['math','kicad','nanocoder']:
 for s in ['train','eval','references','gate_ids']:
  shutil.copy2(p/'setup'/f'{d}_{s}.json',r/'setup'/f'{d}_{s}.json')
END'''
# cwd-relative parent needs absolute correction
bootstrap=bootstrap.replace("r=Path('.')","r=Path('.').resolve()")
c.shell('prepare',bootstrap+'\n'+ '\n'.join('SD_DOMAIN='+d+' python prepare.py' for d in ['math','kicad','nanocoder']),EXTRA)
for d in ['math','kicad','nanocoder']:
 # Every numerical/runtime class covered on short and long actual target outputs.
 c.shell('gate_'+d,'\n'.join(f'SD_DOMAIN={d} python evaluate.py --gate --variant {v}' for v in ['svd2','mean','centered','radial','tangent']),EXTRA)
for i,v in enumerate(['svd1','svd2','svd4','without_svd2','mean','centered','radial','tangent']):
 c.shell('eval_'+v,'\n'.join(f'SD_DOMAIN={d} python evaluate.py --variant {v}' for d in ['math','kicad','nanocoder']),EXTRA)
c.shell('collect','python collect.py',EXTRA)
if __name__=='__main__':c.sync()
