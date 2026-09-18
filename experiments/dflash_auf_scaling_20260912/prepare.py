"""Build nested cache manifests without copying features or generating tokens."""
from pathlib import Path
import json,hashlib,torch
R=Path(__file__).resolve().parent;ROOT=R.parent
sources={'math':['dflash_auf512_20260912/features/math'], 'kicad':['dflash_auf512_20260912/features/kicad','dflash_kicad_auf_data_scale_20260910/features/full'], 'nanocoder':['dflash_auf512_20260912/features/nanocoder','dflash_nanocoder_scale_20260909/features/expanded']}
R.joinpath('validation').mkdir(exist_ok=True)
report={}
for d,dirs in sources.items():
 refs=json.loads((ROOT/'dflash_auf512_20260912/setup'/f'{d}_references.json').read_text());eval_ids={x['group_id'] for x in refs};seen=set();items=[];files=[]
 for folder in dirs:
  for p in sorted((ROOT/folder).glob('*.pt')):
   x=torch.load(p,mmap=True,weights_only=True,map_location='cpu');assert len(x['rows'])==len(x['features'])
   files.append({'path':str(p.resolve()),'bytes':p.stat().st_size,'rows':len(x['rows'])})
   for i,row in enumerate(x['rows']):
    assert row['group_id'] not in eval_ids,('eval overlap',d,row['group_id'])
    key=hashlib.sha256(json.dumps(row['prompt_token_ids']).encode()).hexdigest()
    if key in seen:continue
    n=min(len(row['full_ids']),len(row['prompt_token_ids'])+4096)
    assert row['full_ids']==row['prompt_token_ids']+row['output_ids']
    assert x['features'][i].ndim==2 and x['features'][i].shape==(len(row['full_ids']),12800)
    assert n>len(row['prompt_token_ids'])+1
    items.append({'path':str(p.resolve()),'row':i,'id':row['group_id'],'prompt_hash':key,'length':n});seen.add(key)
 assert len(items)>=4096
 report[d]={'available_unique':len(items),'sources':files,'cells':{}}
 for n in [4096,8192,12288,16384]:
  chosen=(items*((n+len(items)-1)//len(items)))[:n]
  data={'domain':d,'presentations':n,'unique_examples':len(set(x['prompt_hash'] for x in chosen)),'response_cap':4096,'items':chosen}
  p=R/'setup'/f'{d}_{n}.json';p.write_text(json.dumps(data));report[d]['cells'][str(n)]={'unique':data['unique_examples'],'manifest_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 print(d,report[d]['available_unique'],report[d]['cells'],flush=True)
(R/'validation/cache_inventory.json').write_text(json.dumps(report,indent=2))
