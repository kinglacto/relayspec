"""Explicit transfer E/H ownership on pinned vLLM; target verifier unchanged.
Derived from our cross-size extension, restricted to mapped DFlash. GPU gate required.
"""
import os
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
class Phase2DFlash(DFlashQwen3ForCausalLM):pass

def install():
 from vllm import ModelRegistry
 from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
 ModelRegistry.register_model('Phase2DFlash','vllm_runtime:Phase2DFlash')
 if getattr(SpecDecodeBaseProposer,'phase2_installed',False):return
 olde=SpecDecodeBaseProposer._maybe_share_embeddings;oldh=SpecDecodeBaseProposer._maybe_share_lm_head
 def embedding(self,target):
  if isinstance(self.model,Phase2DFlash):return
  return olde(self,target)
 def head(self,target):
  if isinstance(self.model,Phase2DFlash):return
  return oldh(self,target)
 SpecDecodeBaseProposer._maybe_share_embeddings=embedding;SpecDecodeBaseProposer._maybe_share_lm_head=head;SpecDecodeBaseProposer.phase2_installed=True

class Phase2Worker:
 def phase2_stats(self):
  import torch
  from vllm.utils import jit_monitor
  return {'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'device':torch.cuda.get_device_name(),'jit_events':getattr(jit_monitor,'phase2_count',0)}
 def phase2_monitor(self):
  from vllm.utils import jit_monitor
  if not hasattr(jit_monitor,'phase2_count'):
   jit_monitor.phase2_count=0;old=jit_monitor._handle_jit_event
   def hook(**kwargs):jit_monitor.phase2_count+=1;return old(**kwargs)
   jit_monitor._handle_jit_event=hook
  return True
