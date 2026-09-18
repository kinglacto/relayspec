from safe_benchmark_worker import SafeWorker
import torch
class BatchWorker(SafeWorker):
 def sd_batch_stats(self):
  d=getattr(getattr(self.model_runner,'drafter',None),'model',None)
  return {'trace':getattr(d,'sd_trace',{}),'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'device':torch.cuda.get_device_name(),'target_count':1,'drafter_count':int(d is not None)}
 def sd_kernel_check(self):
  from vllm.lora.request import LoRARequest
  from pathlib import Path
  r=self.model_runner;d=r.drafter.model;root=Path(__file__).resolve().parents[2]
  adapters=[LoRARequest('math',1,str(root/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(root/'experiments/dflash_kicad_mechanism_20260908/adapter')),LoRARequest('rust',3,str(root/'experiments/dflash_coding_lora_20260908/adapter'))]
  checks=[]
  for ids in [(3,1,2,3,2,1),(1,)*17+(3,)*9+(2,)*33,(2,1,3)]:
   r._set_active_loras(ids,ids,set(adapters));torch.manual_seed(11);h=torch.randn(len(ids),12800,device='cuda',dtype=torch.bfloat16)
   base=d.model.fc(h).float();expected=base.clone()
   for i,idx in enumerate(ids):
    A=d.sd_bank['A'][idx-1,0].float();B=d.sd_bank['B'][idx-1,0].float()
    expected[i:i+1]+=(h[i:i+1].float()@A.T)@B.T
   d.sd_in_proposal=True
   try:actual=d.combine_hidden_states(h).float()
   finally:d.sd_in_proposal=False
   # BF16 factors/output + FP32 accumulation: compare against explicit per-row adapter.
   rel=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected));assert rel<.012,rel
   checks.append({'mapping':ids,'relative_l2_error':rel,'max_abs_error':float((actual-expected).abs().max())})
  return {'passed':True,'checks':checks,'slots':d.sd_slots}
