"""Live counterfactual: auxiliary base Qwen features, original AUF factors, tokenwise projection.
Target LoRA remains the verifier. Auxiliary teacher KV/graphs use the existing vLLM teacher backend.
"""
import os,torch,inspect
from pathlib import Path
from teacher_backend import NaiveQwen3ForCausalLM,TeacherContext
from safetensors.torch import load_file
R=Path(__file__).resolve().parent
class PerpendicularQwen3ForCausalLM(NaiveQwen3ForCausalLM):pass
_INSTALLED=False
def install():
 global _INSTALLED
 if _INSTALLED:return
 _INSTALLED=True
 from vllm import ModelRegistry
 from vllm.v1.spec_decode.dflash import DFlashProposer
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
 ModelRegistry.register_model('PerpendicularQwen3ForCausalLM','perpendicular_runtime:PerpendicularQwen3ForCausalLM')
 oldinit=DFlashProposer.__init__;oldload=DFlashProposer.load_model;oldpropose=DFlashProposer.propose;oldcombine=DFlashQwen3ForCausalLM.combine_hidden_states
 def init(self,vllm_config,device,runner=None):
  oldinit(self,vllm_config,device,runner=runner);self.runner=runner
 def load(self,target):
  oldload(self,target);self.transfer_teacher=TeacherContext(self,target.teacher)
  d=os.environ['SD_DOMAIN'];p=R.parent/'dflash_auf_scale_20260910/modules'/d/'seen_16000/final.pt'
  if d=='nanocoder':p=R.parent/'dflash_nanocoder_sampled_auf_20260911/modules/full/fusion_r56/final.pt'
  z=torch.load(p,weights_only=True,map_location=self.device)
  self.sd_A=next(v.float() for k,v in z.items() if 'lora_A' in k);self.sd_B=next(v.float() for k,v in z.items() if 'lora_B' in k)
  self.sd_F0=load_file(str(R.parents[1]/'model_staging/dflash_qwen3_4b/draft/model.safetensors'))['fc.weight'].to(self.device).float()
  assert self.sd_A.shape==(56,12800) and self.sd_B.shape==(2560,56)
  # The target adapter must never supply nonzero LoRA tensors to teacher-prefixed modules.
  self.sd_teacher=target.teacher
 def propose(self,*args,**kwargs):
  bound=inspect.signature(oldpropose).bind(self,*args,**kwargs);a=bound.arguments
  h=a['target_hidden_states'];h0=self.transfer_teacher(a['target_token_ids'],a['target_positions'],a['common_attn_metadata'])
  assert h.shape==h0.shape and h.shape[-1]==12800
  h=h.float();h0=h0.float();t=(h-h0)@self.sd_F0.T;c=(h@self.sd_A.T)@self.sd_B.T
  parallel=(c*t).sum(-1,keepdim=True)/t.square().sum(-1,keepdim=True).clamp_min(1e-20)*t
  self.model.sd_perpendicular=c-parallel
  try:return oldpropose(self,*args,**kwargs)
  finally:self.model.sd_perpendicular=None
 def combine(self,h):
  u=oldcombine(self,h);delta=getattr(self,'sd_perpendicular',None)
  return u if delta is None else (u.float()+delta).to(u.dtype)
 DFlashProposer.__init__=init;DFlashProposer.load_model=load;DFlashProposer.propose=propose
 DFlashQwen3ForCausalLM.combine_hidden_states=combine
