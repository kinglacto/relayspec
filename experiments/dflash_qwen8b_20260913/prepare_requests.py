"""Two-domain equal mixture; immutable workload reused across hardware/methods."""
from pathlib import Path
import sys,json,random,hashlib,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'dflash_portable_deployment_20260913'))
from router import Router
from contract import messages
r=R/'router';out=r/'serving';out.mkdir(exist_ok=True);(out/'router').mkdir(exist_ok=True)
for name in ['router.npz','vocabulary.json']:shutil.copy2(r/'modules'/name,out/'router'/name)
shutil.copy2(r/'setup/systems.json',out/'systems.json');systems=json.loads((out/'systems.json').read_text());router=Router(out/'router');domains=['math','codealpaca'];source=R.parent/'dflash_ready_20260913/setup/qwen8b_data'
rows=json.loads((r/'setup/eval.json').read_text());train=json.loads((r/'data/train.json').read_text());original={x['group_id']:x for d in domains for x in json.loads((source/f'{d}_eval.json').read_text())}
for x in rows:assert messages(x['label'],x['text'],systems,domains)==original[x['group_id']]['messages']
random.Random(42).shuffle(rows);gate=[x for i in range(2) for x in [r for r in train if r['label']==i][:2]]
records={}
for policy in ['oracle','learned']:
 payload={}
 for key,data in [('gate',gate),('full',rows)]:
  payload[key]=[dict(group_id=x['group_id'],text=x['text'],source_domain=x['label'],domain=x['label'] if policy=='oracle' else router.predict(x['text'])[0],max_tokens=2048) for x in data]
 assert len(payload['full'])==256 and all(sum(x['source_domain']==i for x in payload['full'])==128 for i in range(2))
 p=out/f'requests_{policy}_trial0.json';p.write_text(json.dumps(payload,indent=2));records[policy]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),accuracy=sum(x['domain']==x['source_domain'] for x in payload['full'])/256)
(r/'results/workload.json').write_text(json.dumps(records,indent=2));print(records)
