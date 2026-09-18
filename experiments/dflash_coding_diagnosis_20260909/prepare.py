from common import *
import numpy as np
req=json.loads((ROOT/'experiments/dflash_multilora_serving_20260909/setup/requests.json').read_text())['full']
cs=json.loads((ROOT/'experiments/dflash_cs_awq_20260909/measurements/full_ar/ar.json').read_text())['rows'];csp=json.loads((ROOT/'experiments/dflash_cs_awq_20260909/setup/eval.json').read_text())
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(PAIR/'target',local_files_only=True)
ci={x['group_id']:x for x in csp}
req += [{'domain':3,'group_id':x['group_id'],'prompt_token_ids':tok.apply_chat_template(ci[x['group_id']]['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False),'reference_ids':x['output_ids'],'reference_finish':x['finish_reason']} for x in cs]
for d,name in enumerate(DOMAINS):
 rows=sorted([x for x in req if x['domain']==d],key=lambda x:(len(x['reference_ids']),x['group_id']))
 selected=[rows[i] for i in np.linspace(0,len(rows)-1,32,dtype=int)]
 result=[{'group_id':x['group_id'],'prompt_token_ids':x['prompt_token_ids'],'full_ids':x['prompt_token_ids']+x['reference_ids'][:4096],'full_response_length':len(x['reference_ids']),'finish_reason':x['reference_finish']} for x in selected]
 assert len({x['group_id'] for x in result})==32
 put(R/'setup'/f'{name}_eval.json',result)
put(R/'setup/contract.json',{'domains':DOMAINS,'heldout_examples_per_domain':32,'selection':'32 uniformly spaced ranks in response-length-sorted existing128 evaluation outputs; ties by group_id','response_token_cap_for_features':4096,'no_new_decode':True,'factor_sources':[{'path':str(p),'sha256':sha(p)} for p in FACTORS],'upstream_specforge_revision':'953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef'})
