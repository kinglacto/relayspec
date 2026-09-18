from safe_benchmark_worker import SafeWorker
import torch
class BatchWorker(SafeWorker):
 def sd_install_monitor(self):
  super().sd_install_monitor()
  from vllm.utils import jit_monitor
  if not hasattr(jit_monitor,'sd_event_details'):
   jit_monitor.sd_event_details=[];previous=jit_monitor._handle_jit_event
   def traced(**kwargs):
    jit_monitor.sd_event_details.append({k:repr(v) for k,v in kwargs.items()})
    return previous(**kwargs)
   jit_monitor._handle_jit_event=traced
  return True
 def sd_stats(self):
  from vllm.utils import jit_monitor
  return {**super().sd_stats(),'jit_details':getattr(jit_monitor,'sd_event_details',[])}
 def sd_batch_stats(self):
  d=getattr(getattr(self.model_runner,'drafter',None),'model',None)
  return {'trace':getattr(d,'sd_trace',{}),'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'device':torch.cuda.get_device_name(),'device_uuid':str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),'target_count':1,'drafter_count':int(d is not None)}
 @torch.inference_mode()
 def sd_kernel_check(self):
  from vllm.lora.request import LoRARequest
  from pathlib import Path
  r=self.model_runner;d=r.drafter.model;root=Path(__file__).resolve().parents[2]
  adapters=[LoRARequest('math',1,str(root/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(root/'experiments/dflash_kicad_mechanism_20260908/adapter')),LoRARequest('nanocoder',3,str(root/'experiments/dflash_nanocoder_20260909/adapter'))]
  checks=[];original=d.sd_bank;original_has_bias=d.sd_has_bias
  synthetic={**original,'A':torch.zeros_like(original['A']),'B':torch.zeros_like(original['B']),'bias':torch.zeros_like(original['bias'])}
  dev=synthetic['A'].device;coords=torch.arange(2560,device=dev);strength=max(1.,float(d.model.fc.weight.float().square().sum(1).mean().sqrt()))
  for domain in range(3):
   if d.sd_matrix_mask[domain]:
    synthetic['A'][domain,0,:,:56]=torch.eye(56,device=dev)
    synthetic['B'][domain,0,coords,coords%56]=4.*strength*(domain+1)
   synthetic['bias'][domain]=torch.sin(coords.float()*.17+domain)*strength*(domain+1)
  low={**original,'A':torch.zeros_like(original['A']),'B':torch.zeros_like(original['B']),'bias':torch.zeros_like(original['bias'])}
  for domain in range(3):
   if d.sd_matrix_mask[domain]:
    low['A'][domain,0,:,:56]=torch.eye(56,device=dev)
    low['B'][domain,0,coords,coords%56]=2.*(domain+1)
   low['bias'][domain]=torch.sin(coords.float()*.17+domain)*(domain+1)
  try:
   for phase,bank in [('fitted',original),('low_amplitude_rounding',low),('synthetic_routing',synthetic)]:
    d.sd_bank=bank;d.sd_has_bias=bool(bank['bias'].abs().any());d.sd_slots=None
    for ids in [(3,1,2,3,2,1),(1,)*17+(3,)*9+(2,)*33,(2,1,3),(1,2)*8,(3,)*17,(1,),(2,)*64]:
     r._set_active_loras(ids,ids,set(adapters));torch.manual_seed(11);h=torch.randn(len(ids),12800,device='cuda',dtype=torch.bfloat16)
     base=d.model.fc(h).float();expected=base.clone();staged=base.clone()
     for i,idx in enumerate(ids):
      A=bank['A'][idx-1,0].float();B=bank['B'][idx-1,0].float()
      delta=(h[i:i+1].float()@A.T)@B.T;bias=bank['bias'][idx-1].float();expected[i:i+1]+=delta+bias
      staged[i:i+1]=((base[i:i+1]+delta.to(torch.bfloat16).float()).to(torch.bfloat16).float()+bias).to(torch.bfloat16).float()
     d.sd_in_proposal=True
     try:actual=d.combine_hidden_states(h).float()
     finally:d.sd_in_proposal=False
     rel=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected));assert rel<.012,(phase,rel)
     correction_error=float((actual-expected).norm()/(expected-base).norm().clamp_min(1e-20))
     if phase=='low_amplitude_rounding':assert torch.equal(actual,staged),(ids,float((actual-staged).abs().max()))
     if phase=='synthetic_routing':assert correction_error<.02,(ids,rel,correction_error,float((expected-base).norm()/base.norm()))
     checks.append({'phase':phase,'mapping':ids,'staged_reference_exact':bool(torch.equal(actual,staged)) if phase=='low_amplitude_rounding' else None,'relative_l2_error':rel,'correction_relative_error':correction_error,'correction_to_base_norm':float((expected-base).norm()/base.norm()),'max_abs_error':float((actual-expected).abs().max())})
  finally:
   d.sd_bank=original;d.sd_has_bias=original_has_bias;d.sd_slots=None
   r._set_active_loras((1,2,3),(1,2,3),set(adapters))
  return {'passed':True,'checks':checks,'slots':d.sd_slots,'original_bank_restored':True,'synthetic_base_rms_scale':strength,'synthetic_routing_note':'Strong distinguishable domain corrections expose routing errors even when fitted updates are small; no generation uses synthetic corrections.'}

_mapper_kernel_check=BatchWorker.sd_kernel_check
@torch.inference_mode()
def _body_kernel_check(self):
 import os
 if os.environ['SD_BATCH_MODE']!='body':return _mapper_kernel_check(self)
 from vllm.lora.layers import LoRAMapping
 d=self.model_runner.drafter.model;checks=[]
 for name,p in [*d.sd_body_projections.items(),('context_kv',d.sd_body_context_projection)]:
  for ids in [(1,2,3,1,3,2),(3,)*16,(2,1)*32,(1,),(2,)*17]:
   p.manager.update_metadata(LoRAMapping(ids,ids,is_prefill=True),[1,2,3],3,151936)
   torch.manual_seed(13)
   x=torch.randn(len(ids),p.A[0].shape[-1],device='cuda',dtype=torch.bfloat16)
   actual=p.apply(x,torch.zeros(len(ids),sum(p.sizes),device='cuda',dtype=torch.bfloat16)).float()
   expected=[]
   for i,domain in enumerate(ids):
    expected.append(torch.cat([(x[i].float()@a[domain-1].float().T)@b[domain-1].float().T for a,b in zip(p.A,p.B)]))
   expected=torch.stack(expected)
   rel=float((actual-expected).norm()/expected.norm().clamp_min(1e-15))
   assert rel<.012,(name,ids,rel)
   checks.append({'projection':name,'domains':list(ids),'relative_l2_error':rel})
 # Replay with changed adapter IDs through fixed GPU metadata addresses.
 for name,p in [*d.sd_body_projections.items(),('context_kv',d.sd_body_context_projection)]:
  ids=(1,2,3,1,2,3)
  p.manager.update_metadata(LoRAMapping(ids,ids,is_prefill=True),[1,2,3],3,151936)
  x=torch.randn(6,p.A[0].shape[-1],device='cuda',dtype=torch.bfloat16)
  y=torch.zeros(6,sum(p.sizes),device='cuda',dtype=torch.bfloat16)
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):y.zero_();p.apply(x,y)
  torch.cuda.current_stream().wait_stream(stream)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   y.zero_();p.apply(x,y)
  for ids in [(1,2,3,1,2,3),(3,1,2,3,1,2),(2,)*6]:
   p.manager.update_metadata(LoRAMapping(ids,ids,is_prefill=True),[1,2,3],3,151936)
   graph.replay();torch.cuda.synchronize()
   expected=torch.stack([torch.cat([(x[i].float()@a[idx-1].float().T)@b[idx-1].float().T for a,b in zip(p.A,p.B)]) for i,idx in enumerate(ids)])
   rel=float((y.float()-expected).norm()/expected.norm().clamp_min(1e-15))
   assert rel<.012,('graph_replay',name,ids,rel)
   checks.append({'projection':name,'domains':list(ids),'relative_l2_error':rel,'graph_replay':True})
 for pm in [d.sd_body_context,d.sd_body_query]:pm.update_metadata(LoRAMapping((0,),(0,),is_prefill=True),[1,2,3],3,151936)
 return {'passed':True,'checks':checks,'resident_factor_bytes':d.sd_body_bank_bytes,'backend':'upstream Punica shrink/expand; all query and fused context projections'}
BatchWorker.sd_kernel_check=_body_kernel_check
