from safe_benchmark_worker import SafeWorker
class PerpendicularWorker(SafeWorker):
 def sd_stats(self):
  z=super().sd_stats();z['jit_events']+=z['teacher_graph_captures']
  if not getattr(self,'sd_teacher_audited_after_warmup',False):
   self.sd_assert_sharing();self.sd_teacher_audited_after_warmup=True
  return z
 def sd_assert_sharing(self):
  z=super().sd_assert_sharing();teacher=self.model_runner.model.teacher
  # LoRA manager may wrap teacher projections, but no target LoRA weight belongs there.
  import torch
  from vllm.lora.layers.base import BaseLayerWithLoRA
  checked=0
  for module in teacher.modules():
   if isinstance(module,BaseLayerWithLoRA):
    for name in ['lora_a_stacked','lora_b_stacked']:
     tensors=getattr(module,name,[])
     if torch.is_tensor(tensors):tensors=[tensors]
     for tensor in tensors:assert torch.count_nonzero(tensor)==0,'Target LoRA contaminated auxiliary base teacher'
    checked+=1
  z['teacher_lora_wrappers_zero']=checked;return z
