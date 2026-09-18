from safe_benchmark_worker import SafeWorker
import torch,os,time
class SharedWorker(SafeWorker):
 def sd_assert_sharing(self):
  if os.environ.get('SD_ENGINE_TARGET')!='cs':return super().sd_assert_sharing()
  from vllm.lora.layers.base import BaseLayerWithLoRA
  t=self.model_runner.model;d=self.model_runner.drafter.model
  for module in [d.model.embed_tokens,d.lm_head,t.model.embed_tokens,t.lm_head]:assert not isinstance(module,BaseLayerWithLoRA)
  assert d.model.embed_tokens.weight.data_ptr()==t.model.embed_tokens.weight.data_ptr()
  assert d.lm_head.weight.data_ptr()==t.lm_head.weight.data_ptr()
  return {'passed':True,'full_quantized_target':True,'weight_storage_shared':True}
 def sd_select(self,domain):
  assert domain in [0,1,2];mode=os.environ.get('SD_SERVE_MODE','native')
  if mode not in ['select','router','scratch']:return {'domain':domain,'mode':mode}
  d=self.model_runner.drafter.model;assert d.sd_base_filled;m=d.sd_mixture;start=time.perf_counter()
  if d.sd_active_domain==domain:return {'domain':domain,'mode':mode,'changed':False,'worker_switch_seconds':0.}
  m.select(domain)
  if mode=='select':
   G=m.A.shape[1];I=m.A.shape[-1]
   for i in range(G):torch.mm(m.B[domain,i],m.A[domain,i],out=d.sd_workspace[:,i*I:(i+1)*I])
   if m.residual:d.sd_workspace.add_(m.base)
   d.model.fc.weight.copy_(d.sd_workspace)
  torch.cuda.synchronize();d.sd_active_domain=domain
  return {'domain':domain,'mode':mode,'worker_switch_seconds':time.perf_counter()-start}
 def sd_model_memory(self):
  models=[self.model_runner.model]
  if getattr(self.model_runner,'drafter',None) is not None:models.append(self.model_runner.drafter.model)
  seen={};containers=set()
  def record(value):
   if isinstance(value,(list,tuple,dict)):
    if id(value) in containers:return
    containers.add(id(value))
   if isinstance(value,torch.Tensor):
    if value.device.type=='cuda':seen[value.untyped_storage().data_ptr()]=value.untyped_storage().nbytes()
   elif isinstance(value,(list,tuple)):
    for item in value:record(item)
   elif isinstance(value,dict):
    for item in value.values():record(item)
  for model in models:
   # Include non-registered stacked LoRA tensors as well as parameters/buffers.
   # Module recursion is handled by modules(), not by chasing arbitrary objects.
   for module in model.modules():
    for value in vars(module).values():record(value)
  return {'unique_model_tensor_bytes':sum(seen.values()),'scope':'deduplicated CUDA tensor storage reachable in model-module attributes and containers; excludes allocator/KV state outside these models','allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'target_count':1,'drafter_count':len(models)-1}
