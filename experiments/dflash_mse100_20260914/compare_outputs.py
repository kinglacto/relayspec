"""Full-cohort output equality between MSE100 and MSE50; does not imply AR equality."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent;E=R.parent
read=lambda p:json.loads(p.read_text())
old_manifest=read(E/'dflash_mse50_20260914/manifest.json')
for f in read(R/'manifest.json')['fits']:
 if f['family']!='lora':continue
 d=f['domain'];prior=next(x for x in old_manifest['fits'] if x['id']==f['comparators'][0]);data={}
 for frac,fit in [(50,prior),(100,f)]:
  rows=[];node=fit.get('eval_node','node09' if d=='kicad' else 'node08')
  for w in range(4):
   wn=fit.get('eval_worker_nodes',{}).get(str(w),node)
   p=E/f'dflash_mse{frac}_20260914/results/{wn}/dflash_ready_20260913/measurements/{d}_bfloat16_full_mse{frac}_part{w}.json'
   if not p.exists() or not read(p).get('complete'):break
   rows+=read(p)['methods']['probe']
  if len(rows)==128:
   data[frac]={x['group_id']:x for x in rows};assert len(data[frac])==128
 if set(data)!={50,100}:continue
 assert data[50].keys()==data[100].keys()
 bad=[k for k in data[50] if data[50][k]['output_ids']!=data[100][k]['output_ids']]
 out={'domain':d,'mse50_vs_mse100_exact_outputs':128-len(bad),'total':128,'different_ids':bad,'qualification':'Compares the two speculative runs; not an AR equivalence certificate.'}
 (R/f'results/{d}_output_comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(d,128-len(bad),'/128 exact')
for f in read(R/'manifest.json')['fits']:
 if f['family']!='phase2':continue
 prior=next(x for x in old_manifest['fits'] if x['id']==f['comparators'][0])
 for task in f['tasks']:
  data={}
  for frac,fit in [(50,prior),(100,f)]:
   node=fit.get('eval_node','node08');rows=[]
   for w in range(fit.get('eval_workers',{}).get(task,1)):
    wn=fit.get('eval_worker_nodes',{}).get(task,{}).get(str(w),node)
    p=E/f'dflash_mse{frac}_20260914/results/{wn}/dflash_phase2_20260913/measurements/{fit["id"]}_{task}_part{w}.json'
    if not p.exists() or not read(p).get('complete'):break
    rows+=read(p)['rows']
   if len(rows)!=128:continue
   data[frac]={x['id']:x for x in rows};assert len(data[frac])==128
  if set(data)!={50,100}:continue
  assert data[50].keys()==data[100].keys()
  bad=[k for k in data[50] if data[50][k]['output_ids']!=data[100][k]['output_ids']]
  out={'fit':f['id'],'task':task,'mse50_vs_mse100_exact_outputs':128-len(bad),'total':128,'different_ids':bad,'qualification':'Two speculative runs compared; not AR equivalence.'}
  (R/f'results/{f["id"]}_{task}_output_comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(f['id'],task,128-len(bad),'/128 exact')
