"""Bounded actual-target hidden-state causality and cached-feature checks."""
from common import *
import os,torch
from sampling import key
rows=json.loads((R/'rollouts/long_gate/00000.json').read_text())['rows'];chosen_indices=sorted(range(len(rows)),key=lambda i:len(rows[i]['full_ids']));chosen_indices=[chosen_indices[0],chosen_indices[-1]];chosen=[rows[i] for i in chosen_indices];index={}
for x in chosen:
 cut=len(x['prompt_token_ids'])+min(16,max(1,len(x['output_ids'])//2))
 for ids in [x['full_ids'],x['full_ids'][:cut],x['full_ids'][:cut]+[100]*(len(x['full_ids'])-cut)]:index[key(ids)]={'boundary':len(x['prompt_token_ids']),'group_id':x['group_id']}
ip=R/'setup/causal_index.json';put(ip,index);os.environ['SD_CAPTURE_INDEX']=str(ip);os.environ['SD_CAPTURE_DENSE_CHECK']='1'
import capture_runtime
capture_runtime.install()
from runtime import llm,request
from vllm import PoolingParams
engine=llm(pool=True)
def encode(ids):return engine.encode([{'prompt_token_ids':ids}],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request(),use_tqdm=False)[0].outputs.data.cpu()
saved=torch.load(R/'features/long_gate/00000.pt',weights_only=True,mmap=True);checks=[]
for i,x in enumerate(chosen):
 cut=len(x['prompt_token_ids'])+min(16,max(1,len(x['output_ids'])//2));full=encode(x['full_ids']);prefix=encode(x['full_ids'][:cut]);changed=encode(x['full_ids'][:cut]+[100]*(len(x['full_ids'])-cut))
 assert torch.equal(prefix,full[:cut]) and torch.equal(changed[:cut],full[:cut]);assert torch.equal(full,saved['features'][chosen_indices[i]])
 checks.append({'group_id':x['group_id'],'prefix_exact':True,'future_intervention_exact':True,'cached_batch_features_exact':True})
put(R/'validation/capture_causality.json',{'passed':True,'checks':checks})
