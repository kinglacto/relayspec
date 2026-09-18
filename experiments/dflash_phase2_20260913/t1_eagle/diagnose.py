"""Trace actual chosen EAGLE tree branch versus its own AR target at first divergence."""
from pathlib import Path
import sys,json,torch
E=Path(__file__).resolve().parent;P=E.parent;ROOT=P.parents[1];sys.path[:0]=[str(ROOT/'experiments/dflash_ready_20260913/compat/EAGLE'),str(P)]
from common import read,put,path
import eagle.model.ea_model as mod
from transformers import AutoTokenizer
c=read(P/'configs/T1.json');model=mod.EaModel.from_pretrained(base_model_path=str(path(c['target_model'])),ea_model_path=str(ROOT/'model_staging/eagle3_qwen3_8b'),total_token=60,depth=7,top_k=10,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval();model.tokenizer=AutoTokenizer.from_pretrained(path(c['target_model']))
trace={};pending=None
oldpost=mod.evaluate_posterior;oldup=mod.update_inference_inputs
def posterior(logits,candidates,lp):
 global pending
 b,a,s=oldpost(logits,candidates,lp);pending=logits[int(b),:int(a)+1].detach();return b,a,s
def update(*args,**kw):
 start=args[0].shape[1]
 vals,ids=pending.float().topk(4,dim=-1)
 for j,(v,i) in enumerate(zip(vals.tolist(),ids.tolist())):trace[start+j+1]={'ids':i,'values':v}
 return oldup(*args,**kw)
mod.evaluate_posterior=posterior;mod.update_inference_inputs=update
artrace={};arposition=0
def arhook(m,args,kw,out):
 global arposition
 tokens=kw.get('input_ids',args[0] if args else None);arposition+=tokens.shape[1];v,i=out.logits[0,-1].float().topk(4);artrace[arposition]={'ids':i.tolist(),'values':v.tolist()}
model.base_model.register_forward_hook(arhook,with_kwargs=True)
report=[]
for task in ['math','gsm','code','chat']:
 old=read(E/'validation'/f'{task}.json');rows={x['id']:x for x in read(P/'data/workloads/qwen'/f'{task}_development.json')}
 for x in old['rows']:
  row=rows[x['id']];inp=torch.tensor([row['prompt_token_ids']],device='cuda');P0=inp.shape[1];trace.clear();artrace.clear();arposition=0
  with torch.inference_mode():b,_,_=model.eagenerate(inp,temperature=0,max_new_tokens=64,max_length=8192,log=True);a,_,_=model.naivegenerate(inp,temperature=0,max_new_tokens=64,max_length=8192,log=True)
  a=a[0,P0:].tolist();b=b[0,P0:].tolist();j=next((i for i,(v,w) in enumerate(zip(a,b)) if v!=w),None)
  z={'task':task,'id':x['id'],'ar_ids':a,'eagle_ids':b,'first_difference':j,'ar_tokens':len(a),'eagle_tokens':len(b),'length_contract':'upstream stops after complete accepted block when new_tokens > requested cap'}
  if j is not None:z.update(ar_logits=artrace.get(P0+j),eagle_logits=trace.get(P0+j),ar_token=a[j],eagle_token=b[j])
  report.append(z);put(E/'validation/diagnosis.json',report);print(task,j,flush=True)
