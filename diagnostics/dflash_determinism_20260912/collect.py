from pathlib import Path
import sys,json,shlex
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parents[1]/'experiments/dflash_auf_scaling_20260912'));import controller as c
remote='/scratch/node09/yashas.kotre/spec_decode/diagnostics/'+R.name
script='from pathlib import Path;import json;r=Path('+repr(remote)+');print(json.dumps({str(p.relative_to(r)):p.read_text() for p in r.glob("measurements/**/*.json")}))'
for name,data in json.loads(c.ssh('python3 -c '+shlex.quote(script))).items():
 p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data)
for folder in sorted((R/'measurements').glob('*')):
 values={}
 for side in ['ar','native']:
  p=folder/(side+'.json')
  if p.exists():
   x=json.loads(p.read_text());values[side]=x
   print(folder.name,side,'complete',x.get('complete'),'rows',len(x.get('rows',[])),'tok/s',x.get('tokens_per_second'))
 if len(values)==2:
  ar={x['group_id']:x for x in values['ar']['rows']};nat={x['group_id']:x for x in values['native']['rows']};ids=set(ar)&set(nat)
  print('PAIR EXACT',sum((ar[k]['output_ids'],ar[k]['finish_reason'])==(nat[k]['output_ids'],nat[k]['finish_reason']) for k in ids),'/',len(ids))
