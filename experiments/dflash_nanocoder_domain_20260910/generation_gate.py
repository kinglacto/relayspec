from common import *
a=json.loads((R/'rollouts/gate/00000.json').read_text())['rows'];b=json.loads((R/'rollouts/gate_ar/00000.json').read_text())['rows']
assert len(a)==len(b)==32
for x,y in zip(a,b):assert (x['group_id'],x['prompt_token_ids'],x['output_ids'],x['finish_reason'])==(y['group_id'],y['prompt_token_ids'],y['output_ids'],y['finish_reason'])
put(R/'validation/generation.json',{'passed':True,'exact_requests':32,'finish_reasons':sorted(set(x['finish_reason'] for x in a)),'cap':256,'teacher':'NanoCoder-adapted Qwen3-4B; greedy nonthinking','native_spec_vs_AR':True})
print('GENERATION_GATE_PASS')
