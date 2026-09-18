"""Build auditable one-epoch manifests; bounded training data comes only from the gate."""
from pathlib import Path
import argparse,json,torch
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['math','codealpaca']);p.add_argument('--gate',action='store_true');a=p.parse_args()
if a.gate:
 records=json.loads((R/f'setup/{a.domain}_gate.json').read_text())['records'];dest=R/'features'/('check_'+a.domain);dest.mkdir(parents=True,exist_ok=True);rows=[];features=[]
 for r in records:
  x=torch.load(r['path'],weights_only=True,mmap=True);rows.append(x['rows'][0]);features.append(x['features'][0])
 assert len(rows)==16 and len({r['group_id'] for r in rows})==16
 torch.save(dict(rows=rows,features=features),dest/'00000.pt')
else:
 records=[json.loads(p.read_text()) for p in sorted((R/'features'/a.domain).glob('*.json'))]
 assert len(records)==4096 and len({r['group_id'] for r in records})==4096
 assert {r['source_index'] for r in records}==set(range(4096))
 for r in records:assert Path(r['path']).exists() and r['cap']==4096 and r['feature_shape']==[r['length'],20480]
 (R/f'setup/{a.domain}_4096.json').write_text(json.dumps(dict(items=records,unique_examples=4096,presentations=4096,epochs=1,anchors=32,response_cap=4096),indent=2))
