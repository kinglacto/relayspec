"""Sparse auxiliary feature capture using vLLM's pooling runner and Qwen3 kernels."""
import torch
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.layers.pooler.abstract import Pooler
from vllm.model_executor.layers.pooler.common import PoolingParamsUpdate

class SparseContextPooler(Pooler):
 def get_supported_tasks(self):
  return {"token_embed"}
 def get_pooling_updates(self,task):
  return PoolingParamsUpdate()
 def forward(self,hidden_states,pooling_metadata):
  cur=pooling_metadata.get_pooling_cursor()
  sizes=cur.num_scheduled_tokens_cpu.tolist()
  assert sizes==cur.prompt_lens_cpu.tolist(), "Capture requires unchunked prefill"
  outputs=[]
  for h in torch.split(hidden_states,sizes):
   # Positions are deterministic and depend only on sequence length.
   idx=torch.linspace(0,len(h)-1,min(32,len(h)),device=h.device).round().long()
   outputs.append(h.index_select(0,idx).contiguous())
  return outputs

class CaptureQwen3ForCausalLM(Qwen3ForCausalLM):
 is_pooling_model=True
 def __init__(self,*,vllm_config,prefix=""):
  super().__init__(vllm_config=vllm_config,prefix=prefix)
  self.model._set_aux_hidden_state_layers((2,10,18,26,34))
  self.pooler=SparseContextPooler()
 def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None):
  _,aux=self.model(input_ids,positions,intermediate_tensors,inputs_embeds)
  return torch.cat(aux,dim=-1)

def install():
 from vllm import ModelRegistry
 ModelRegistry.register_model("CaptureQwen3ForCausalLM",
                              "capture_runtime:CaptureQwen3ForCausalLM")
