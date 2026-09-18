"""Observational metrics around the pinned SpecForge block forward/objective inputs."""
from shared import *
import argparse,types,torch,time
from assets import load_training,tensor
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
if not a.preflight:gate('diagnose')
raw,draft,cfg=load_training(C,'fivew','auf',8);raw.eval();raw.requires_grad_(False)
original=raw._dflash_objective_chunk_terms;captured=[]
def observe(self,hidden,target_ids,weight_mask,predecessor_ids):
 logits=self.lm_head(hidden.flatten(1,2)).reshape(*target_ids.shape,-1)
 ce=torch.nn.functional.cross_entropy(logits.float().flatten(0,2),target_ids.flatten(),reduction='none').reshape_as(target_ids)
 valid=weight_mask>0;correct=(logits.argmax(-1)==target_ids)|~valid
 support=torch.cat([torch.ones_like(correct[...,:1]),correct[...,:-1]],-1).long().cumprod(-1).bool()&valid
 for i in range(target_ids.shape[1]):captured.append(dict(valid=valid[0,i].tolist(),correct=correct[0,i].tolist(),ce=ce[0,i].tolist(),auf_support=support[0,i].tolist()))
 return original(hidden,target_ids,weight_mask,predecessor_ids)
raw._dflash_objective_chunk_terms=types.MethodType(observe,raw)
rows=read(HERE/'selection.json')['rows'];rows=[r for i,r in enumerate(rows) if i%8 in (0,7)] if a.preflight else rows
variants=read(HERE/'prepared.json')['variants'];result={'complete':False,'rows':[],'source_hashes':source_hashes(),'supervision':'8 identical seeded upstream anchors per saved sequence; full blocks; no fitting'}
for r in rows:
 name=hashlib.sha256(r['id'].encode()).hexdigest();x=torch.load(HERE/'features'/f'{name}_target.pt',weights_only=True);y=torch.load(HERE/'features'/f'{name}_source.pt',weights_only=True);assert x['ids']==y['ids'] and x['positions']==y['positions']
 ids=torch.tensor([x['ids']],device='cuda');h=x['features'].unsqueeze(0).cuda();mask=torch.zeros_like(ids,dtype=torch.float32);mask[:,x['prompt_length']:]=1;ix=x['positions'];ref=y['features'].float().cuda();ht=h[0,ix].float()
 with torch.no_grad():
  for kind in variants:
   state=torch.load(HERE/'exports'/kind/'interface.pt',weights_only=True);draft.fc.W.copy_(state['maps'].cuda());captured.clear();torch.manual_seed(4242)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,acc,metrics=raw(ids,h,mask,collect_detailed_metrics=False)
   mapped=draft.fc.map_features(ht);fusion=draft.fc.fusion;gain=draft.hidden_norm.weight.float();eps=cfg.rms_norm_eps
   def norm(z):return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*gain
   u=norm(mapped@fusion.T);v=norm(ref@fusion.T);err=(u-v).square().sum(-1)/(v.square().sum(-1)+1e-6)
   assert torch.isfinite(err).all() and torch.isfinite(loss)
   seg={}
   for segment in ['prompt','response']:
    keep=torch.tensor([i<x['prompt_length'] if segment=='prompt' else i>=x['prompt_length'] for i in ix],device='cuda');seg[segment]={'context_relative_mse':float(err[keep].mean()),'context_cosine':float(torch.nn.functional.cosine_similarity(u[keep],v[keep]).mean()),'positions':int(keep.sum())}
   result['rows'].append(dict(id=r['id'],task=r['task'],variant=kind,segments=seg,blocks=list(captured),auf_loss=float(loss),accuracy=float(acc)))
   put(HERE/('validation/diagnose_preflight.json' if a.preflight else 'results/diagnostics.json'),result)
result['complete']=True;put(HERE/('validation/diagnose_preflight.json' if a.preflight else 'results/diagnostics.json'),result)
