"""P4 held-out descriptive reconstruction error; never used for checkpoint selection."""
from pathlib import Path
import sys,argparse,time
E=Path(__file__).resolve().parent;P=E.parent;sys.path.insert(0,str(P))
import torch
from transformers import AutoModel
from common import read,put,path,config,revision,sha,require_same_tokens
from plan import cell
from assets import tensor
p=argparse.ArgumentParser();p.add_argument('--pair',choices=['T1','T3'],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();c=config(P/'configs'/f'{a.pair}.json');require_same_tokens(c)
if not a.preflight:assert read(E/f'{a.pair}_readiness.json')['passed']
models=[AutoModel.from_pretrained(path(c[k]),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval() for k in ['target_model','source_model']]
weights={loss:torch.load(P/'runs'/cell(a.pair,'fivew',loss)/'interface.pt',weights_only=True) for loss in ['mse','auf','decay7']}
gain=tensor(path(c['source_draft']),'hidden_norm.weight').cuda().float();eps=read(path(c['source_draft'])/'config.json')['rms_norm_eps']
def norm(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*gain
rows=read(path(c['eval']['math']));ar=read(P/'measurements'/f'{a.pair}_ar_math_part0.json');assert ar['complete'];refs={r['id']:r for r in ar['rows']};assert set(refs)=={r['id'] for r in rows}
if a.preflight:rows=[min(rows,key=lambda x:len(x['prompt_token_ids'])),max(rows,key=lambda x:len(x['prompt_token_ids']))]
out=E/('validation' if a.preflight else 'results')/f'{a.pair}_residuals.json'
contract={'config':revision(c),'code':sha(__file__),'reference':sha(P/'measurements'/f'{a.pair}_ar_math_part0.json'),'weights':{k:sha(P/'runs'/cell(a.pair,'fivew',k)/'interface.pt') for k in weights}}
result={'complete':False,'contract':contract,'rows':[],'selection':'32 evenly spaced response positions on fixed AR trajectories; diagnostic only, no training or model selection'}
if out.exists():
 result=read(out);assert result['contract']==contract
with torch.inference_mode():
 for r in rows:
  if r['id'] in {x['id'] for x in result['rows']}:continue
  toks=r['prompt_token_ids']+refs[r['id']]['output_ids'];start=len(r['prompt_token_ids']);positions=torch.linspace(start,len(toks)-1,min(32,len(toks)-start)).long().unique().cuda();assert len(positions)>0
  ids=torch.tensor([toks],device='cuda');features=[];t0=time.perf_counter()
  for m,layers in zip(models,[c['target_layers'],c['source_layers']]):
   o=m(input_ids=ids,use_cache=False,output_hidden_states=True);features.append(torch.stack([o.hidden_states[i+1][0,positions].float() for i in layers]));del o
  ht,hs=features;metrics={}
  for loss,z in weights.items():
   w=z['maps'].float().cuda();f=z['fusion'].float().cuda();pred=torch.einsum('lnd,lsd->lns',ht,w);ref=hs
   source=norm(ref.permute(1,0,2).flatten(1)@f.T);mapped=norm(pred.permute(1,0,2).flatten(1)@f.T)
   layer=((pred-ref).square().sum(-1)/ref.square().sum(-1).clamp_min(1e-6)).mean(-1)
   metrics[loss]={'relative_feature_mse':layer.tolist(),'relative_context_mse':float(((mapped-source).square().sum(-1)/source.square().sum(-1).clamp_min(1e-6)).mean()),'context_cosine':float(torch.nn.functional.cosine_similarity(mapped,source).mean())}
   assert torch.isfinite(layer).all() and all(torch.isfinite(torch.tensor(v)).all() for v in metrics[loss].values())
  result['rows'].append({'id':r['id'],'positions':positions.tolist(),'metrics':metrics,'prefill_seconds':time.perf_counter()-t0});put(out,result)
result['complete']=len(result['rows'])==len(rows);put(out,result)
print(a.pair,len(result['rows']))
