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
  import os
  from vllm.lora.layers import LoRAMapping
  from fusion_kernel import fused_bank
  d=self.model_runner.drafter.model;checks=[]
  import json
  from pathlib import Path
  domains=len(json.loads(Path(os.environ['SD_MODEL_CONFIG']).read_text())['deployment_domains'])
  for raw_pattern in [[1,2,3],[3,1,3,2,1,2],[1]*17+[3]*9+[2]*33,[2]*64]:
   pattern=[1+(i-1)%domains for i in raw_pattern]
   ids=torch.tensor(pattern,device='cuda',dtype=torch.int64)
   if os.environ['SD_BATCH_MODE']=='mapped':
    h=torch.randn(len(pattern),d.sd_full_bank.shape[-1],device='cuda',dtype=torch.bfloat16)
    actual=fused_bank(h,d.sd_full_bank,ids)
    expected=torch.stack([torch.nn.functional.linear(h[i].float(),d.sd_full_bank[k].float()) for i,k in enumerate(pattern)])
    err=float((actual.float()-expected).norm()/expected.norm().clamp_min(1e-8));assert err<.01,err
    # Replay changed expert IDs in a captured graph, detecting stale routing.
    fused_bank(h,d.sd_full_bank,ids);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):captured=fused_bank(h,d.sd_full_bank,ids)
    swapped=ids.roll(1);ids.copy_(swapped);graph.replay();torch.cuda.synchronize()
    expected=torch.stack([torch.nn.functional.linear(h[i].float(),d.sd_full_bank[int(k)].float()) for i,k in enumerate(swapped)])
    replay=float((captured.float()-expected).norm()/expected.norm().clamp_min(1e-8));assert replay<.01,replay
    checks.append({'tokens':len(pattern),'relative_error':err,'graph_replay_error':replay})
   else:
    for proj in [*d.sd_body_projections.values(),d.sd_body_context_projection]:
     proj.manager.update_metadata(LoRAMapping(tuple(pattern),tuple(pattern),is_prefill=True),[1,2,3],3,151936)
     x=torch.randn(len(pattern),proj.A[0].shape[-1],device='cuda',dtype=torch.bfloat16);y=torch.zeros(len(pattern),sum(proj.sizes),device='cuda',dtype=torch.bfloat16)
     actual=proj.apply(x,y);parts=[]
     for A,B in zip(proj.A,proj.B):
      parts.append(torch.stack([(x[i].float()@A[k-1].float().T)@B[k-1].float().T for i,k in enumerate(pattern)]))
     expected=torch.cat(parts,dim=-1);err=float((actual.float()-expected).norm()/expected.norm().clamp_min(1e-8));assert err<.025,err
     checks.append({'tokens':len(pattern),'relative_error':err})
  return {'passed':True,'checks':checks,'mode':os.environ['SD_BATCH_MODE']}
