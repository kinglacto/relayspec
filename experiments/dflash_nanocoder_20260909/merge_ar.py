"""Merge disjoint AR shards into canonical evaluation order without retiming."""
from common import *
parts=[json.loads((R/f'measurements/full_ar/ar_part{i}.json').read_text()) for i in range(2)]
assert all(p['complete'] and len(p['rows'])==64 for p in parts)
lookup={r['group_id']:r for p in parts for r in p['rows']};order=json.loads((R/'setup/eval.json').read_text());assert len(lookup)==128
out=dict(parts[0]);out['rows']=[lookup[x['group_id']] for x in order];out['setup_and_warmup_seconds']=sum(p['setup_and_warmup_seconds'] for p in parts);out['merged_from']=['ar_part0.json','ar_part1.json'];out['complete']=True
put(R/'measurements/full_ar/ar.json',out)
