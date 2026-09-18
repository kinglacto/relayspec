from pathlib import Path
import json
R=Path(__file__).resolve().parent;order=[r['group_id'] for r in json.loads((R/'setup/eval.json').read_text())]
workers=json.loads((R/'setup/eval_execution.json').read_text())['workers']
gpu_by_worker={}
for tag,v in [('matched','native'),('uniform','fusion_r56'),('decay7','fusion_r56'),('auf','fusion_r56')]:
 side='native' if v=='native' else 'mapped';folder=R/'measurements'/f'{tag}_{v}';parts=[json.loads(p.read_text()) for p in folder.glob(side+'_part*.json')];assert len(parts)==workers and all(p['complete'] for p in parts)
 for part in parts:
  uuids={r['device'][0]['device_uuid'] for r in part['rows']};assert len(uuids)==1
  uid=next(iter(uuids));w=part['worker'];assert w not in gpu_by_worker or gpu_by_worker[w]==uid;gpu_by_worker[w]=uid
 rows=[r for p in parts for r in p['rows']];idx={r['group_id']:r for r in rows};assert len(rows)==len(idx)==128 and set(idx)==set(order)
 (folder/(side+'.json')).write_text(json.dumps({'complete':True,'rows':[idx[i] for i in order],'setup_and_warmup_seconds':sum(p['setup_and_warmup_seconds'] for p in parts),'workers':workers},indent=2)+'\n')
