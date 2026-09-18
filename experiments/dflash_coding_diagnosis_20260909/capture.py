from common import *
import argparse,os,time
p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=DOMAINS);p.add_argument('--count',type=int,default=32);p.add_argument('--base-counterfactual',action='store_true');p.add_argument('--destination');a=p.parse_args();d=DOMAINS.index(a.domain)
rows=json.loads((R/'setup'/f'{a.domain}_eval.json').read_text())
if a.count==2:rows=[rows[0],rows[-1]]
else:rows=rows[:a.count]
from sampling import key
idx={key(x['full_ids']):{'boundary':len(x['prompt_token_ids']),'group_id':x['group_id']} for x in rows}
if a.count==2:
 for x in rows:
  cut=len(x['prompt_token_ids'])+max(1,min(128,(len(x['full_ids'])-len(x['prompt_token_ids']))//2));idx[key(x['full_ids'][:cut])]={'boundary':len(x['prompt_token_ids']),'group_id':x['group_id']}
  changed=x['full_ids'][:cut]+[100]*(len(x['full_ids'])-cut);idx[key(changed)]={'boundary':len(x['prompt_token_ids']),'group_id':x['group_id']}
out=Path(a.destination) if a.destination else R;tag=('base_' if a.base_counterfactual else 'adapted_')+a.domain
tag+=('_gate' if a.count==2 else '')
ip=out/'setup'/f'capture_{tag}_{a.count}.json';put(ip,idx);os.environ['SD_CAPTURE_INDEX']=str(ip);os.environ['SD_CAPTURE_DENSE_CHECK']='1'
import capture_runtime
capture_runtime.install()
import torch
from vllm import LLM,PoolingParams
from vllm.lora.request import LoRARequest
model=PAIR/'target' if d!=3 or a.base_counterfactual else ROOT/'experiments/dflash_cs_awq_20260909/target'
kw=dict(model=str(model),dtype='bfloat16',max_model_len=12288,max_num_seqs=4,max_num_batched_tokens=12288,gpu_memory_utilization=.75,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},pooler_config={'task':'token_embed'},enable_chunked_prefill=False,compilation_config={'mode':0})
if d!=3 and not a.base_counterfactual:kw.update(enable_lora=True,max_lora_rank=64,max_loras=1)
engine=LLM(**kw);request=LoRARequest(a.domain,1,str(ADAPTERS[d])) if d!=3 and not a.base_counterfactual else None
records=[]
for i,x in enumerate(rows):
 dst=out/'features'/tag/f'{i:03d}.pt';dst.parent.mkdir(parents=True,exist_ok=True)
 start=time.perf_counter();o=engine.encode([{'prompt_token_ids':x['full_ids']}],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request,use_tqdm=False)[0]
 h=o.outputs.data.to(dtype=torch.bfloat16,device='cpu');assert h.shape==(len(x['full_ids']),12800) and torch.isfinite(h).all()
 causal=None
 if a.count==2:
  cut=len(x['prompt_token_ids'])+max(1,min(128,(len(x['full_ids'])-len(x['prompt_token_ids']))//2))
  prefix=engine.encode([{'prompt_token_ids':x['full_ids'][:cut]}],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request,use_tqdm=False)[0].outputs.data.to(dtype=torch.bfloat16,device='cpu')
  err=float(torch.linalg.vector_norm(prefix.float()-h[:cut].float())/torch.linalg.vector_norm(h[:cut].float()))
  changed=x['full_ids'][:cut]+[100]*(len(x['full_ids'])-cut)
  changed_h=engine.encode([{'prompt_token_ids':changed}],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request,use_tqdm=False)[0].outputs.data.to(dtype=torch.bfloat16,device='cpu')
  repeated=engine.encode([{'prompt_token_ids':x['full_ids']}],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request,use_tqdm=False)[0].outputs.data.to(dtype=torch.bfloat16,device='cpu')
  assert torch.equal(changed_h[:cut],h[:cut]),'Same-shape future-token intervention changed prefix states'
  assert torch.equal(repeated,h),'Identical prefill not deterministic'
  assert err<(.03 if d==3 and not a.base_counterfactual else .003),('Unexplained shape discrepancy',err)
  causal={'prefix_tokens':cut,'relative_l2_difference_across_lengths':err,'same_length_future_intervention_exact':True,'identical_repeat_exact':True,'interpretation':'INT4 shape-dependent numerical variation' if err>.003 else 'prefix stable','passed':True}
 torch.save({'row':x,'h':h.contiguous()},dst);records.append({'file':str(dst.relative_to(out)),'group_id':x['group_id'],'seconds':time.perf_counter()-start,'bytes':dst.stat().st_size,'sha256':sha(dst),'causality':causal})
 print('CAPTURE',tag,i+1,len(rows),flush=True)
put(out/'validation'/f'capture_{tag}_{a.count}.json',{'passed':True,'count':len(rows),'counterfactual_representation_only':a.base_counterfactual,'records':records})
