from common import *
import os
for src,dst in [('00000','00000'),('00032','04096')]:
 for folder,exts in [('rollouts',['.json']),('features',['.pt','.json'])]:
  for ext in exts:
   p=R/folder/'long_gate'/(src+ext);q=R/folder/'expanded'/(dst+ext)
   if q.exists():assert sha(p)==sha(q)
   else:os.link(p,q)
print('LONG_GATE_REUSED')

p=R/'exports/initial';p.parent.mkdir(exist_ok=True)
if not p.exists():p.symlink_to(R.parent/'dflash_nanocoder_20260909/exports/full',target_is_directory=True)
