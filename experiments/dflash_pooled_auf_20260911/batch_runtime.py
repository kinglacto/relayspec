"""Request-indexed fusion using upstream target Punica metadata and kernels.
Requires padded drafter batches: h retains the target token order. Original
DFlash context normalization, attention, sampling and verification are untouched.
"""
import os

def install():
 import torch
 from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin as Runner
 from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer as Proposer
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as Draft
 oldset=Runner._set_active_loras;oldcombine=Draft.combine_hidden_states;oldpropose=Proposer.propose
 def active(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw):
  result=oldset(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw)
  draft=getattr(getattr(self,'drafter',None),'model',None)
  if draft is None:return result
  manager=self.lora_manager._adapter_manager
  draft.sd_punica=manager._get_punica_wrapper('model.layers.0.self_attn.qkv_proj')
  draft.sd_token_mapping=token_lora_mapping
  if not hasattr(draft,'sd_trace'):draft.sd_trace={'steps':0,'mixed_steps':0,'three_domain_steps':0,'max_target_tokens':0,'slot_updates':0}
  if os.environ['SD_BATCH_MODE']=='mapped':
   if not hasattr(draft,'sd_A'):
    bank=torch.load(os.environ['SD_BATCH_BANK'],weights_only=True,map_location=draft.model.fc.weight.device)
    assert bank['rank']==bank['alpha']==56 and bank['residual'];assert bank['domains']==['math','kicad','nanocoder']
    draft.sd_bank=bank
    draft.sd_has_bias=bool(bank['bias'].abs().any())
    draft.sd_matrix_mask=bank['matrix_active']
    draft.sd_bias=torch.zeros(4,2560,device=draft.model.fc.weight.device,dtype=torch.float32)
    if not all(draft.sd_matrix_mask):
     draft.sd_matrix_punica=type(draft.sd_punica)(self.max_num_tokens,12,draft.model.fc.weight.device,lora_config=draft.sd_punica.lora_config)
    dev=draft.model.fc.weight.device
    draft.sd_A=torch.zeros(3,64,12800,device=dev,dtype=torch.bfloat16)
    draft.sd_B=torch.zeros(3,2560,64,device=dev,dtype=torch.bfloat16)
    draft.sd_scratch=torch.empty(1,self.max_num_tokens,64,device=dev,dtype=torch.float32)
    draft.sd_slots=None
   slots=tuple(manager.lora_index_to_id);assert len(slots)==3
   if slots!=draft.sd_slots:
    draft.sd_A.zero_();draft.sd_B.zero_();draft.sd_bias.zero_()
    for slot,adapter in enumerate(slots):
     if adapter is not None:
      assert adapter in [1,2,3]
      draft.sd_A[slot,:56].copy_(draft.sd_bank['A'][adapter-1,0]);draft.sd_B[slot,:,:56].copy_(draft.sd_bank['B'][adapter-1,0]);draft.sd_bias[slot].copy_(draft.sd_bank['bias'][adapter-1])
    draft.sd_slots=slots;draft.sd_trace['slot_updates']+=1
   if hasattr(draft,'sd_matrix_punica'):
    from vllm.lora.layers import LoRAMapping
    masked=lambda xs:tuple(i if i>0 and draft.sd_matrix_mask[i-1] else 0 for i in xs)
    mapping=LoRAMapping(masked(token_lora_mapping),masked(prompt_lora_mapping),is_prefill=draft.sd_punica.is_prefill)
    draft.sd_matrix_punica.update_metadata(mapping,list(draft.sd_slots),3,151936)
  return result
 def propose(self,*a,**kw):
  model=self.model
  if hasattr(model,'sd_punica'):
   assert not self.vllm_config.speculative_config.disable_padded_drafter_batch
   model.sd_in_proposal=True
   h=kw.get('target_hidden_states');assert h is not None
   mapping=model.sd_token_mapping[:h.shape[0]];assert len(mapping)==h.shape[0] and all(x in [1,2,3] for x in mapping)
   t=model.sd_trace;distinct=len(set(mapping));t['steps']+=1;t['mixed_steps']+=int(distinct>1);t['three_domain_steps']+=int(distinct==3);t['max_target_tokens']=max(t['max_target_tokens'],len(mapping))
  try:return oldpropose(self,*a,**kw)
  finally:model.sd_in_proposal=False
 def combine(self,h):
  out=oldcombine(self,h)
  if os.environ['SD_BATCH_MODE']!='mapped' or not getattr(self,'sd_in_proposal',False):return out
  assert h.ndim==2 and h.shape[0]<=self.sd_scratch.shape[1]
  buf=self.sd_scratch[:,:h.shape[0],:]
  punica=getattr(self,'sd_matrix_punica',self.sd_punica)
  punica.add_shrink(buf,h,(self.sd_A,),1.)
  punica.add_expand(out,buf,(self.sd_B,),(2560,),add_inputs=True)
  if self.sd_has_bias:out=(out.float()+self.sd_bias[self.sd_punica.token_lora_indices[:h.shape[0]]]).to(out.dtype)
  return out
 Runner._set_active_loras=active;Proposer.propose=propose;Draft.combine_hidden_states=combine
