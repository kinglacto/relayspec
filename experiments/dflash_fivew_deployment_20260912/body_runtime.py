"""DFlash body multi-LoRA: upstream Punica kernels, distinct context/query maps.
One native drafter, three resident rank128 banks. No weight swapping or router.
Pinned DFlash's fused context GEMM/norm/RoPE/cache path is preserved.
"""
import os,inspect,textwrap,types

def install():
 import torch
 from vllm.config import LoRAConfig
 from vllm.lora.layers import LoRAMapping
 from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
 from vllm.model_executor.models import qwen3_dflash as upstream
 from vllm.v1.spec_decode.dflash import DFlashProposer
 from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin as Runner
 Draft=upstream.DFlashQwen3ForCausalLM
 load=Draft.load_weights;active=Runner._set_active_loras;inputs=DFlashProposer.set_inputs_first_pass
 class Projection:
  def __init__(self, weights, manager, max_tokens):
   self.A=tuple(x[0].contiguous().bfloat16() for x in weights)
   self.B=tuple((2*x[1]).contiguous().bfloat16() for x in weights)
   self.sizes=tuple(b.shape[1] for b in self.B)
   self.manager=manager
   self.scratch=torch.empty(len(weights),max_tokens,128,device=self.A[0].device,dtype=torch.float32)
  def apply(self,x,y):
   buf=self.scratch.view(-1)[:len(self.A)*x.shape[0]*128].view(len(self.A),x.shape[0],128)
   self.manager.add_shrink(buf,x,self.A,1.)
   self.manager.add_expand(y,buf,self.B,self.sizes,add_inputs=True)
   return y
 def loaded(self,*a,**kw):
  result=load(self,*a,**kw)
  dev=self.model.fc.weight.device
  cfg=LoRAConfig(max_loras=3,max_lora_rank=128,max_cpu_loras=3)
  self.sd_body_context=PunicaWrapperGPU(8192,12,dev,lora_config=cfg)
  self.sd_body_query=PunicaWrapperGPU(192,12,dev,lora_config=cfg)
  for pm in [self.sd_body_context,self.sd_body_query]:pm.update_metadata(LoRAMapping((0,),(0,),is_prefill=True),[1,2,3],3,151936)
  saved=torch.load(os.environ['SD_BODY_BANK'],map_location=dev,weights_only=True)
  assert saved['domains']==['math','kicad','nanocoder'] and saved['rank']==128 and saved['alpha']==256
  self.sd_body_projections={};ctx=[]
  for i,layer in enumerate(self.model.layers):
   def pair(name):
    v=saved['layers'][str(i)][name];return v['A'],v['B']
   for attr,names in [('self_attn.qkv_proj',['q_proj','k_proj','v_proj']),('self_attn.o_proj',['o_proj']),('mlp.gate_up_proj',['gate_proj','up_proj']),('mlp.down_proj',['down_proj'])]:
    obj=layer
    for part in attr.split('.'):obj=getattr(obj,part)
    proj=Projection([pair(n) for n in names],self.sd_body_query,192)
    orig=obj.forward
    def forward(x,*args,_original=orig,_proj=proj,**kwargs):
     out,bias=_original(x,*args,**kwargs)
     return _proj.apply(x,out),bias
    obj.forward=forward
    self.sd_body_projections[f'{i}.{attr}']=proj
   ctx.extend([pair('k_proj'),pair('v_proj')])
  self.sd_body_context_projection=Projection(ctx,self.sd_body_context,8192)
  # Replace only the projection expression; upstream layout/norm/RoPE unchanged.
  fn=self.model._project_context_kv.__func__
  source=textwrap.dedent(inspect.getsource(fn))
  old='all_kv_flat = F.linear(\n        normed_context_states, self._fused_kv_weight, self._fused_kv_bias\n    )'
  assert source.count(old)==1,'Upstream projection changed; audit required'
  source=source.replace(old,old+'\n    all_kv_flat = self.sd_body_context_projection.apply(normed_context_states, all_kv_flat)')
  ns=dict(fn.__globals__);exec(source,ns)
  self.model.sd_body_context_projection=self.sd_body_context_projection
  self.model._project_context_kv=types.MethodType(ns['_project_context_kv'],self.model)
  self.sd_body_bank_bytes=sum(t.numel()*t.element_size() for p in [*self.sd_body_projections.values(),self.sd_body_context_projection] for t in (*p.A,*p.B))
  return result
 def setactive(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw):
  result=active(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw)
  d=getattr(getattr(self,'drafter',None),'model',None)
  if d is not None and hasattr(d,'sd_body_context'):
   d.sd_body_context.update_metadata(LoRAMapping(tuple(token_lora_mapping),tuple(prompt_lora_mapping),is_prefill=True),[1,2,3],3,151936)
  return result
 def setinputs(self,*a,**kw):
  bound=inspect.signature(inputs).bind(self,*a,**kw);cad=bound.arguments['cad']
  starts=cad.query_start_loc_cpu.tolist();mapping=self.model.sd_token_mapping
  ids=[mapping[int(x)] for x in starts[:-1]]
  assert len(ids)==cad.batch_size() and all(x in [1,2,3] for x in ids)
  query=tuple(x for x in ids for _ in range(16))
  self.model.sd_body_query.update_metadata(LoRAMapping(query,tuple(ids),is_prefill=True),[1,2,3],3,151936)
  return inputs(self,*a,**kw)
 Draft.load_weights=loaded;Runner._set_active_loras=setactive;DFlashProposer.set_inputs_first_pass=setinputs
