from math_metrics import MetricsWorker
class AuditWorker(MetricsWorker):
 def fingerprints(self):
  import hashlib,torch
  model=self.model_runner.model
  out={}
  for name,t in list(model.named_parameters())+list(model.named_buffers()):
   a=t.detach().contiguous().cpu()
   out[name]={'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
  for name,module in model.named_modules():
   for attr in ['lora_a_stacked','lora_b_stacked']:
    for i,t in enumerate(getattr(module,attr,())):
     a=t.detach().contiguous().cpu();out[name+'.'+attr+'.'+str(i)]={'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
  draft=getattr(self.model_runner,'drafter',None)
  sharing=None
  if draft:
   sharing={'embedding_type':type(draft.model.model.embed_tokens).__name__,'target_embedding_type':type(model.model.embed_tokens).__name__,'same_embedding_object':draft.model.model.embed_tokens is model.model.embed_tokens,'head_type':type(draft.model.lm_head).__name__}
  return {'draft_sharing':sharing,'tensors':out,'class':str(type(model)),'loaded_loras':list(self.list_loras()) if getattr(self.model_runner,'lora_manager',None) is not None else [],'gpu':self.sd_stats()}
