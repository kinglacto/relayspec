"""Request-indexed full-five-W exports; canonical target verification unchanged."""
import os,json
from pathlib import Path
DOMAIN_COUNT=len(json.loads(Path(os.environ['SD_MODEL_CONFIG']).read_text())['deployment_domains'])

def install():
 import torch
 from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin as Runner
 from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer as Proposer
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as Draft
 from fusion_kernel import fused_bank
 oldset=Runner._set_active_loras;oldpropose=Proposer.propose;oldcombine=Draft.combine_hidden_states
 def active(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw):
  result=oldset(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw)
  d=getattr(getattr(self,'drafter',None),'model',None)
  if d is None:return result
  d.sd_token_mapping=token_lora_mapping
  if not hasattr(d,'sd_trace'):d.sd_trace={'steps':0,'mixed_steps':0,'three_domain_steps':0,'max_target_tokens':0,'slot_updates':0}
  if os.environ['SD_BATCH_MODE']=='mapped':
   dev=d.model.fc.weight.device
   if not hasattr(d,'sd_full_bank'):
    saved=torch.load(os.environ['SD_BATCH_BANK'],weights_only=True,map_location=dev)
    import json
    from pathlib import Path
    cfg=json.loads(Path(os.environ['SD_MODEL_CONFIG']).read_text())
    assert saved['domains']==cfg['deployment_domains'] and saved['architecture']=='five-W'
    assert saved['weights'].shape[1:]==d.model.fc.weight.shape, 'Wrong target-size mapper bank'
    d.sd_full_bank=torch.cat([d.model.fc.weight.detach()[None],saved['weights']],0).contiguous().bfloat16()
    d.sd_group_ids=torch.zeros(self.max_num_tokens,device=dev,dtype=torch.int64)
   assert all(x in range(DOMAIN_COUNT+1) for x in token_lora_mapping)
   d.sd_group_ids.zero_();d.sd_group_ids[:len(token_lora_mapping)].copy_(torch.tensor(token_lora_mapping,device='cpu',dtype=torch.int64),non_blocking=False)
  return result
 def propose(self,*a,**kw):
  d=self.model;d.sd_in_proposal=True
  if hasattr(d,'sd_token_mapping'):
   assert not self.vllm_config.speculative_config.disable_padded_drafter_batch
   h=kw.get('target_hidden_states');assert h is not None
   ids=d.sd_token_mapping[:h.shape[0]];assert len(ids)==h.shape[0] and all(i in range(1,DOMAIN_COUNT+1) for i in ids)
   tr=d.sd_trace;tr['steps']+=1;tr['mixed_steps']+=int(len(set(ids))>1);tr['three_domain_steps']+=int(len(set(ids))==3);tr['max_target_tokens']=max(tr['max_target_tokens'],len(ids))
  try:return oldpropose(self,*a,**kw)
  finally:d.sd_in_proposal=False
 def combine(self,h):
  if os.environ['SD_BATCH_MODE']=='mapped' and getattr(self,'sd_in_proposal',False):
   return fused_bank(h.contiguous(),self.sd_full_bank,self.sd_group_ids[:h.shape[0]])
  return oldcombine(self,h)
 Runner._set_active_loras=active;Proposer.propose=propose;Draft.combine_hidden_states=combine
