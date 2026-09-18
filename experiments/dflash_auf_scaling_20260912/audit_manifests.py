from pathlib import Path
import json,random,torch,hashlib
R=Path(__file__).resolve().parent;root=R.parent;report={}
for d in ['math','kicad','nanocoder']:
 base=json.loads((R/'setup'/f'{d}_4096.json').read_text())['items']
 original=[]
 for p in sorted((root/'dflash_auf512_20260912/features'/d).glob('*.pt')):
  x=torch.load(p,mmap=True,weights_only=True)
  original.extend((str(p.resolve()),i,row['group_id'],len(row['full_ids'])) for i,row in enumerate(x['rows']))
 assert [(x['path'],x['row'],x['id'],x['length']) for x in base]==original,('base differs',d)
 for n in [4096,8192,12288,16384]:
  m=json.loads((R/'setup'/f'{d}_{n}.json').read_text());assert len(m['items'])==n and m['items'][:4096]==base
  if n>4096:assert m['items'][:n-4096]==json.loads((R/'setup'/f'{d}_{n-4096}.json').read_text())['items']
  shards=[m['items'][i:i+32] for i in range(0,n,32)];random.Random(42).shuffle(shards);counts=[0,0]
  for pi,entries in enumerate(shards):
   assert len(entries)==32
   for start in range(0,32,2):counts[(pi*16+start//2)%2]+=2
  assert counts==[n//2,n//2]
  for e in [min(m['items'],key=lambda x:x['length']),max(m['items'],key=lambda x:x['length']),m['items'][-1]]:
   x=torch.load(e['path'],mmap=True,weights_only=True);h=x['features'][e['row']][:e['length']];assert torch.isfinite(h).all()
 report[d]={'base_exactly_matches_reused_cohort':True,'nested_manifests':True,'two_gpu_batch_counts_verified':True,'short_long_tail_features_finite':True}
(R/'validation/manifest_audit.json').write_text(json.dumps(report,indent=2));print(report)
