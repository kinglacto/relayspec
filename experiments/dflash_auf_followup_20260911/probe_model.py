"""Pinned upstream DFlash blocks; custom fixed-anchor diagnostic readout."""
from common import *
import torch,types
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import Qwen3Config

def build():
 Draft,Online,_=load_upstream();cfg=Qwen3Config.from_pretrained(PAIR/'draft');cfg._attn_implementation='sdpa'
 draft=Draft(cfg).to(torch.bfloat16);draft.load_state_dict(load_file(PAIR/'draft/model.safetensors'),strict=True);draft.requires_grad_(False)
 index=json.loads((PAIR/'target/model.safetensors.index.json').read_text());file=PAIR/'target'/index['weight_map']['model.embed_tokens.weight']
 with safe_open(file,framework='pt') as f:w=f.get_tensor('model.embed_tokens.weight')
 embed=nn.Embedding.from_pretrained(w,freeze=True);head=nn.Linear(w.shape[1],w.shape[0],bias=False,dtype=w.dtype);head.weight=embed.weight
 model=Online(draft,head,embed,mask_token_id=151669,block_size=16,attention_backend='sdpa',num_anchors=8,loss_decay_gamma=None,objective_chunk_blocks=2,loss_type='dflash').cuda().eval()
 def fixed(self,seq_len,loss_mask,device,max_valid_anchors=None):return self.fixed_anchors,torch.ones_like(self.fixed_anchors,dtype=torch.bool)
 model._sample_anchor_positions=types.MethodType(fixed,model)
 return model,draft.fc.weight.detach().float().clone()
def inputs(model,row,h):
 ids=torch.tensor(row['full_ids'],device='cuda')[None];S=ids.shape[1];p=len(row['prompt_token_ids']);mask=torch.zeros_like(ids,dtype=torch.float32);mask[:,p:]=1
 assert S-p>=2
 model.fixed_anchors=torch.linspace(p,S-2,min(8,S-p-1),device='cuda').round().long().unique()[None]
 return ids,h[None].cuda(),mask

def score(model,row,h,gradient=False,check=False,reference=None):
 ids,hs,mask=inputs(model,row,h)
 ctx=torch.enable_grad() if gradient else torch.no_grad()
 with ctx,torch.autocast('cuda',dtype=torch.bfloat16):
  anchors,keep,hidden=model._forward_draft_blocks(ids,hs,mask)
  logits=model.lm_head(hidden).reshape(anchors.shape[1],16,-1).float()
  indices=anchors[0,:,None]+torch.arange(16,device='cuda')[None];valid=(indices<ids.shape[1])&(torch.arange(16,device='cuda')[None]>0)
  labels=ids[0,indices.clamp(max=ids.shape[1]-1)]
  ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none').reshape_as(labels)
  loss=(ce*valid).sum()/valid.sum()
  pred=logits.argmax(-1);ok=(pred==labels)&valid
  true=logits.gather(-1,labels[...,None])[...,0];top=logits.topk(2,dim=-1);other=torch.where(top.indices[...,0]==labels,top.values[...,1],top.values[...,0]);margin=true-other
  prefix=ok[:,1:].long().cumprod(-1)
  records=[]
  for b,anchor in enumerate(anchors[0].tolist()):
   records.append({'anchor':anchor,'response_fraction':(anchor-len(row['prompt_token_ids']))/max(1,len(row['full_ids'])-len(row['prompt_token_ids'])),'valid':valid[b,1:].tolist(),'correct':ok[b,1:].tolist(),'prefix_match':prefix[b].tolist(),'ce':ce[b,1:].detach().tolist(),'target_margin':margin[b,1:].detach().tolist(),'competitor_ids':torch.where(top.indices[b,1:,0]==labels[b,1:],top.indices[b,1:,1],top.indices[b,1:,0]).tolist(),'label_ids':labels[b,1:].tolist(),'prediction_ids':pred[b,1:].tolist()})
  if reference is not None:
   for b,rec in enumerate(records):
    assert rec['anchor']==reference['anchors'][b]['anchor'] and rec['label_ids']==reference['anchors'][b]['label_ids']
    competitor=torch.tensor(reference['anchors'][b]['competitor_ids'],device='cuda')
    rec['native_competitor_margin']=(true[b,1:]-logits[b,1:].gather(-1,competitor[:,None])[:,0]).detach().tolist()
  value=float(loss.detach())
  if gradient:loss.backward()
 if check:
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):canonical=model(ids,hs,mask,collect_detailed_metrics=False)[0]
  assert abs(float(canonical)-value)<.005,(float(canonical),value)
 return {'loss':value,'anchors':records,'valid_tokens':int(valid.sum())}
