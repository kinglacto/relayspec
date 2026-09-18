"""Assemble a predeclared prompt set; require physical-GPU matching per comparison."""
import json

def load_rows(root,domain,variant,order,repair_ids=()):
 paths=sorted((root/'measurements'/f'{domain}_full_{variant}').glob('*_part*.json'))
 assert len(paths)==4
 parts=[json.loads(p.read_text()) for p in paths];assert all(p['complete'] for p in parts)
 allrows=[r for p in parts for r in p['rows']];byid={r['group_id']:r for r in allrows}
 assert len(allrows)==len(byid)==len(order) and set(byid)==set(order)
 if repair_ids:
  paths=sorted((root/'measurements'/f'{domain}_matched_{variant}').glob('*_part*.json'));assert len(paths)==4
  parts=[json.loads(p.read_text()) for p in paths];assert all(p['complete'] for p in parts)
  new=[r for p in parts for r in p['rows']];replacement={r['group_id']:r for r in new}
  assert len(new)==len(replacement)==len(repair_ids) and set(replacement)==set(repair_ids)
  byid.update(replacement)
 return [byid[i] for i in order]

def require_matched(data):
 for trio in zip(*(data[v] for v in ['native','uniform','auf'])):
  assert len({r['group_id'] for r in trio})==1
  assert len({r['device'][0]['device_uuid'] for r in trio})==1,('Physical GPU differs for prompt',trio[0]['group_id'])
