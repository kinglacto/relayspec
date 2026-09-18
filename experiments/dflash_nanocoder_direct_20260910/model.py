"""Direct teacher-forced NTP; no masks, anchor sampling, or block-diffusion loss."""
from common import *
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import load_file,save_file
ARCHES=['linear56','full','mlp56']
LOSSES=['ce','mse','ce_mse']
INITIAL=R/'setup/initial'

class Residual(nn.Module):
 def __init__(self,weight,nonlinear):
  super().__init__();self.register_buffer('base',weight.detach().clone());self.A=nn.Parameter(torch.empty(56,12800,dtype=torch.float32));self.B=nn.Parameter(torch.zeros(2560,56,dtype=torch.float32));nn.init.kaiming_uniform_(self.A,a=5**.5);self.nonlinear=nonlinear
 def forward(self,h):
  a=F.linear(h,self.A)
  if self.nonlinear:a=F.silu(a)
  return F.linear(h,self.base)+F.linear(a,self.B)

class Direct(nn.Module):
 def __init__(self,arch,checkpointing=True):
  super().__init__();DFlash,_,_=load_upstream()
  from transformers import Qwen3Config
  self.config=Qwen3Config.from_pretrained(PAIR/'draft');self.config._attn_implementation='sdpa'
  self.draft=DFlash(self.config).to(dtype=torch.bfloat16)
  state=load_file(INITIAL/'model.safetensors');self.draft.load_state_dict(state,strict=True);self.draft.requires_grad_(False)
  if arch=='full':self.draft.fc.weight=nn.Parameter(self.draft.fc.weight.detach().float())
  else:self.draft.fc=Residual(self.draft.fc.weight,arch=='mlp56')
  self.arch=arch
  idx=json.loads((PAIR/'target/model.safetensors.index.json').read_text())['weight_map']
  with safe_open(PAIR/'target'/idx['model.embed_tokens.weight'],framework='pt') as f:w=f.get_tensor('model.embed_tokens.weight')
  self.embed=nn.Embedding.from_pretrained(w,freeze=True);self.head=nn.Linear(2560,w.shape[0],bias=False,dtype=w.dtype);self.head.weight=self.embed.weight
  if checkpointing:self.draft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 def hidden(self,ids,h):
  assert ids.shape[0]==1 and ids.shape[1]==h.shape[1]
  S=ids.shape[1];q=torch.arange(S,device=ids.device)
  mask=torch.cat([q[None,:]<q[:,None],q[None,:]<=q[:,None]],dim=-1)[None,None]
  positions=torch.cat([q,q])[None]
  return self.draft(position_ids=positions,attention_mask=mask,noise_embedding=self.embed(ids),target_hidden=h,use_cache=False)
 def loss(self,ids,h,teacher,prompt_len,objective,head_chunk=128):
  # Query t consumes x_<=t and target context strictly before t; predicts x_(t+1).
  z=self.hidden(ids[:,:-1],h[:,:-1]);start=prompt_len-1
  z=z[:,start:];labels=ids[:,prompt_len:];target=teacher[:,start:-1]
  assert z.shape[:2]==labels.shape==target.shape[:2] and labels.numel()>0
  mse=(z.float()-target.float()).square().mean()
  ce=z.sum()*0
  if objective!='mse':
   def term(hidden,y):return F.cross_entropy(self.head(hidden).float().reshape(-1,self.head.weight.shape[0]),y.reshape(-1),reduction='sum')
   for j in range(0,z.shape[1],head_chunk):
    # Recompute only vocabulary projection/CE in backward; draft backprop once.
    ce=ce+checkpoint(term,z[:,j:j+head_chunk],labels[:,j:j+head_chunk],use_reentrant=False)
   ce=ce/labels.numel()
  result=ce if objective=='ce' else mse if objective=='mse' else ce+mse
  return result,{'ce':float(ce.detach()),'mse':float(mse.detach()),'labels':labels.numel()}
 def export(self,dst):
  state=load_file(INITIAL/'model.safetensors')
  if self.arch=='full':weight=self.draft.fc.weight
  elif self.arch=='linear56':weight=self.draft.fc.base.float()+self.draft.fc.B@self.draft.fc.A
  else:weight=self.draft.fc.base
  state['fc.weight']=weight.detach().to(dtype=torch.bfloat16,device='cpu').contiguous()
  dst.mkdir(parents=True,exist_ok=True);save_file(state,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
  if self.arch=='mlp56':torch.save({'A':self.draft.fc.A.detach().cpu(),'B':self.draft.fc.B.detach().cpu(),'activation':'silu'},dst/'mlp.pt')
