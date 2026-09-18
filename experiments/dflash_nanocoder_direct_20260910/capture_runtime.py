"""Canonical adapted-target final normalized state; custom identity token pooler."""
import torch
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.layers.pooler.abstract import Pooler
from vllm.model_executor.layers.pooler.common import PoolingParamsUpdate

class IdentityPooler(Pooler):
 def get_supported_tasks(self):return {'token_embed'}
 def get_pooling_updates(self,task):return PoolingParamsUpdate()
 def forward(self,hidden_states,pooling_metadata):
  cursor=pooling_metadata.get_pooling_cursor()
  return list(torch.split(hidden_states,cursor.num_scheduled_tokens_cpu.tolist()))

class CaptureQwen3ForCausalLM(Qwen3ForCausalLM):
 is_pooling_model=True
 def __init__(self,*,vllm_config,prefix=''):
  super().__init__(vllm_config=vllm_config,prefix=prefix)
  self.model._set_aux_hidden_state_layers((2,10,18,26,34))
  self.pooler=IdentityPooler()
 def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None):
  final,aux=self.model(input_ids,positions,intermediate_tensors,inputs_embeds)
  # Final is the canonical post-final-RMSNorm representation used by lm_head.
  return torch.cat([*aux,final],dim=-1)

def install():
 from vllm import ModelRegistry
 ModelRegistry.register_model('CaptureQwen3ForCausalLM','capture_runtime:CaptureQwen3ForCausalLM')
