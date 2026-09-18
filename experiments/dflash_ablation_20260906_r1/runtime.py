"""Custom draft-only operators; native vLLM target verifier and kernels retained."""
import os,json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from modules import ContextServing,Projection,rms

class AblationDFlash(DFlashQwen3ForCausalLM):
 def __init__(self,*,vllm_config,prefix=''):
  super().__init__(vllm_config=vllm_config,prefix=prefix)
  self.transfer=self.config.transfer_ablation
  if self.transfer.get('head')=='post':
   self.lm_head=ParallelLMHead(self.config.draft_vocab_size,4096,prefix=prefix+'.lm_head')
  self.head_transform=nn.Identity()
 def load_weights(self,weights):
  result=super().load_weights(weights)
  root=Path(self.draft_model_config.model)
  extras=load_file(root/'adapters/weights.safetensors',device=str(self.lm_head.weight.device)) if (root/'adapters/weights.safetensors').exists() else {}
  c=self.transfer.get('context')
  if c and (c[1]!='linear'):
   self.model.fc=torch.compile(ContextServing(c[0],c[1],extras.get('context_fusion',self.model.fc.weight.detach()),extras.get('context_adapter')).to(self.lm_head.weight.device),fullgraph=True,dynamic=True)
  h=self.transfer.get('head')
  if h=='pre':self.head_transform=RMSOnly().to(device=self.lm_head.weight.device,dtype=self.lm_head.weight.dtype)
  elif h=='post':
   self.head_transform=Projection(2560,4096,'post').to(device=self.lm_head.weight.device,dtype=self.lm_head.weight.dtype)
   self.head_transform.weight.data.copy_(extras['head_adapter'])
   self.head_transform=torch.compile(self.head_transform,fullgraph=True,dynamic=True)
  return result
 def compute_logits(self,hidden_states):return super().compute_logits(self.head_transform(hidden_states))
class RMSOnly(nn.Module):
 def __init__(self):
  super().__init__()
  from vllm.model_executor.layers.layernorm import RMSNorm
  self.norm=RMSNorm(2560,eps=1e-6)
  self.norm.weight.data.fill_(1);self.norm.weight.requires_grad_(False)
 def forward(self,x):return self.norm(x)

def install():
 from vllm import ModelRegistry
 ModelRegistry.register_model('AblationDFlash','runtime:AblationDFlash')
 import transfer_runtime
 transfer_runtime.install()
 from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
 olde=SpecDecodeBaseProposer._maybe_share_embeddings;oldh=SpecDecodeBaseProposer._maybe_share_lm_head
 def e(self,target):
  if isinstance(self.model,AblationDFlash):return
  return olde(self,target)
 def h(self,target):
  if isinstance(self.model,AblationDFlash):return
  return oldh(self,target)
 SpecDecodeBaseProposer._maybe_share_embeddings=e;SpecDecodeBaseProposer._maybe_share_lm_head=h
