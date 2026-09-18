"""Relocate manifests by exact saved IDs/tokens; never collect new features."""
import json,torch,sys,hashlib
from pathlib import Path
node,d=sys.argv[1:];root=Path('/tmp/yashas.kotre/spec_decode');E=root/'experiments/dflash_small_scaling_20260916'
lookup={}
for f in sorted((root/'experiments/dflash_decay32_20260912/features'/d).glob('*.pt')):
 x=torch.load(f,mmap=True,weights_only=True)
 for i,r in enumerate(x['rows']):lookup[r['group_id']]=(f,i,r)
for n in [16,128,1024,2048]:
 p=E/'p1/setup'/f'{d}_{n}.json';x=json.loads(p.read_text())
 for e in x['items']:
  f,i,r=lookup[e['id']];assert len(r['full_ids'])>=e['length'];assert hashlib.sha256(json.dumps(r['prompt_token_ids']).encode()).hexdigest()==e['prompt_hash']
  # Compare token sequence to original cache whenever available on drained node06.
  orig=Path(str(e['path']).replace('/tmp/yashas.kotre','/scratch/node06/yashas.kotre'))
  if orig.exists():
   old=torch.load(orig,mmap=True,weights_only=True)['rows'][e['row']];assert old['full_ids'][:e['length']]==r['full_ids'][:e['length']]
  e['original_path']=e['path'];e['path']=str(f);e['row']=i
 p.write_text(json.dumps(x))
print(d,'nested manifests ready',len(lookup))
