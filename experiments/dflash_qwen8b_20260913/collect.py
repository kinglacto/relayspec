"""Collect small metadata only; feature tensors remain on the compute node."""
from pathlib import Path
import json,sys,shlex
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
remote='/scratch/node08/yashas.kotre/spec_decode/experiments/'+R.name
script=f'''from pathlib import Path
import json
r=Path({remote!r});out={{}}
for pattern in ['setup/*worker*.json','setup/*diagnosis*.json','setup/*replacement*.json','modules/**/summary.json','modules/**/progress.json']:
 for p in r.glob(pattern):
  try:out[str(p.relative_to(r))]=json.loads(p.read_text())
  except (OSError,json.JSONDecodeError):pass
print(json.dumps(out))
'''
x=json.loads(c.ssh('python3 -c '+shlex.quote(script)))
for name,value in x.items():p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2))
for d in ['math','codealpaca']:
 records={r['source_index']:r for name,v in x.items() if name.startswith('setup/'+d+'_worker') for r in v.get('records',[])}
 print(d,len(records),'examples in completed generation shards')
