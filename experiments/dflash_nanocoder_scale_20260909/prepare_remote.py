from common import *
import os,shutil
O=R.parent/'dflash_nanocoder_20260909'
for d in ['features','rollouts']:(R/d).mkdir(exist_ok=True)
for d in ['features','rollouts']:
 p=R/d/'original'
 if not p.exists():p.symlink_to(O/d/'full',target_is_directory=True)
 for tag in ['expanded','check_native','probe_gate','probe_all']:(R/d/tag).mkdir(exist_ok=True)
for p in sorted((O/'rollouts/full').glob('*.json')):
 if any(x['finish_reason']=='length' for x in json.loads(p.read_text())['rows']):continue
 for source,dest in [(p,R/'rollouts/expanded'/p.name),(O/'features/full'/(p.stem+'.pt'),R/'features/expanded'/(p.stem+'.pt')),(O/'features/full'/(p.stem+'.json'),R/'features/expanded'/(p.stem+'.json'))]:
  if not dest.exists():os.link(source,dest)
rows=json.loads((R/'setup/probe_rows.json').read_text());ext=sorted(rows,key=lambda x:len(x['output_ids']))
put(R/'rollouts/probe_gate/00000.json',{'rows':[ext[0],ext[-1]]})
for i in range(0,len(rows),32):put(R/f'rollouts/probe_all/{i:05}.json',{'rows':rows[i:i+32]})
print('REUSE_READY')
