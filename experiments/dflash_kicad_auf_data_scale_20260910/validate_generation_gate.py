from common import *
import collections
x=json.loads((R/'rollouts/check/00000.json').read_text())['rows'];y=json.loads((R.parent/'dflash_kicad_mapping_20260908/rollouts/full/00000.json').read_text())['rows'];assert len(x)==len(y)==32
for a,b in zip(x,y):
 assert (a['group_id'],a['prompt_token_ids'],a['output_ids'],a['finish_reason'])==(b['group_id'],b['prompt_token_ids'],b['output_ids'],b['finish_reason'])
counts=dict(collections.Counter(a['finish_reason'] for a in x));assert 'stop' in counts and 'length' in counts
put(R/'validation/generation_gate.json',{'passed':True,'exact_requests':32,'finish_reasons':counts,'reference':'previous32 adapted-target collection rows with AR agreement','source_hashes':{p.name:sha(p) for p in R.glob('*.py')}})
print('GENERATION_GATE_PASS',counts)
