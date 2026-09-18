from pathlib import Path
import json
r=Path('/tmp/aryama.murthy')
def brief(v):
 if isinstance(v,dict):return {k:brief(x) for k,x in v.items()}
 if isinstance(v,list):return {'count':len(v),'first':brief(v[0]) if v else None} if len(v)>12 else [brief(x) for x in v]
 if isinstance(v,str):return v[:300]
 return v
for n in ['relayspec-auf-20260911/main-q8-n4096/provenance.json','handoff-transfer-20260911/cross-full4096/index.json','handoff-transfer-20260911/prepared.json']:
 p=r/n;print(n, json.dumps(brief(json.loads(p.read_text())))[:11000])
for n in ['relayspec-auf-20260911/main-l3-n4096/part-0','relayspec-auf-20260911/main-q8-n4096/features','handoff-transfer-20260911/cross-full4096/chunks','yashas-handoff-20260912/control']:
 p=r/n;print('TREE',n,[str(x.relative_to(p)) for x in p.glob('*/*')][:45])
for n in ['relayspec-auf-20260911/workloads-20260911/math-confirmation.jsonl','relayspec-auf-20260911/workloads-20260911/math/confirmation.jsonl']:
 p=r/n
 if p.exists():print('EVAL',n,p.open().readline()[:2200])
import torch
for n in ['relayspec-auf-20260911/main-q8-n4096/features','relayspec-auf-20260911/main-l3-n4096/part-0','handoff-transfer-20260911/cross-full4096/chunks']:
 p=next((r/n).rglob('*.pt'));d=torch.load(p,weights_only=False,map_location='cpu',mmap=True)
 def tensors(x):
  if isinstance(x,torch.Tensor):return {'shape':list(x.shape),'dtype':str(x.dtype)}
  if isinstance(x,dict):return {k:tensors(v) for k,v in x.items()}
  if isinstance(x,list):return {'length':len(x),'first':tensors(x[0]) if x else None}
  return x
 print('TENSOR',str(p),json.dumps(tensors(d))[:8000])
