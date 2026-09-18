"""Preserve exact established workload ordering/caps; update only fresh router choices."""
from pathlib import Path
import json,shutil,hashlib
from router import Router
R=Path(__file__).resolve().parent
for name in ['router.npz','vocabulary.json']:
 (R/'setup/router').mkdir(exist_ok=True);shutil.copy2(R/'modules'/name,R/'setup/router'/name)
router=Router(R/'setup/router');base=json.loads((R/'setup/original_oracle.json').read_text())
assert len(base['full'])==384
records={}
for policy in ['oracle','learned']:
 payload=json.loads(json.dumps(base))
 for section in ['gate','full']:
  for row in payload[section]:
   source=row.get('source_domain',row['domain']);row['source_domain']=source
   row['domain']=source if policy=='oracle' else router.predict(row['text'])[0]
   for key in ['reference_ids','reference_finish','prompt_token_ids']:row.pop(key,None)
 assert all(sum(x['source_domain']==d for x in payload['full'])==128 for d in range(3))
 out=R/'setup'/f'requests_{policy}_trial0.json';out.write_text(json.dumps(payload,indent=2));records[policy]=dict(sha256=hashlib.sha256(out.read_bytes()).hexdigest(),accuracy=sum(x['domain']==x['source_domain'] for x in payload['full'])/384)
(R/'results/workload.json').write_text(json.dumps(records,indent=2))
