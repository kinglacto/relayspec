"""DFlash body multi-LoRA: upstream Punica kernels, distinct context/query maps.
One native drafter, three resident rank-r banks. No weight swapping or router.
Pinned DFlash's fused context GEMM/norm/RoPE/cache path is preserved.

L9 copy of experiments/dflash_fivew_deployment_20260912/body_runtime.py (rank 128, prepared, never launched), which
generalised experiments/dflash_body_mixture_20260911/body_runtime.py (rank 16, GPU-validated on 2026-09-11 with exact
output agreement, 12 clients). vLLM 0.28.0 has no LoRA path for the speculative drafter (the drafter is loaded by
SpecDecodeBaseProposer.load_model -> get_model() after LoRAModelRunnerMixin.load_lora_model has wrapped only the
target; llm_base_proposer.py, dflash.py and qwen3_dflash.py contain no LoRA code), so per-request drafter LoRA needs
this custom integration on vLLM's own Punica shrink/expand kernels (the S-LoRA/Punica mechanism vLLM uses for targets).

The ONLY differences from the fivew file (test_cpu.py T5 diffs the two files line by line):
  * rank r is read from the bank (fivew: literal 128; body_mixture: 16) and alpha == 2r is asserted (both originals
    use alpha = 2r, i.e. B is scaled by 2, unchanged);
  * Punica wrapper capacity follows the server's max_num_seqs (SD_MAX_NUM_SEQS, 32 in the paper's client sweep)
    instead of the literal 12: context wrapper (8192 tokens, max_num_seqs batches), query wrapper
    (max_num_seqs x 16 tokens, i.e. 512 instead of 192);
  * the bank's resident bytes are also exported in an environment-independent attribute for the worker stats.

Amendment A1 (2026-11-08, README section 11; verify_contracts.py S4 lists these lines):
  * CUDA-graph capture: vLLM's lora_shrink/lora_expand return in Python, before launching anything, when the wrapper's
    no_lora_flag_cpu is set. Under the paper profile (compile mode 3, piecewise CUDA graphs) the drafter graphs are
    captured inside DFlashProposer.dummy_run, which never calls set_inputs_first_pass; the fivew start mapping (0,)
    (index -1 = no adapter) therefore made every captured graph omit the 35 query-path LoRA kernels, and replay never
    applied them (the eager context K/V path was unaffected). Both wrappers now start from an all-adapter mapping and
    dummy_run sets the query wrapper to an all-adapter mapping before every dummy/capture run, so the kernels are
    recorded; at replay they read the per-step metadata written by set_inputs_first_pass (the same buffers).
  * hooks in the executed graph: vLLM's AOT compile-cache key (env + config + forward qualname) does not cover runtime
    monkeypatches, so a drafter graph compiled WITHOUT these hooks by another arm is loaded silently (this happened in
    the 2026-11-07 G3b cells). l9_serve.py gives body cells their own cache root; the first proposal asserts that the
    AOT-compiled drafter function inlined this module (its source_info, the record vLLM verifies on every AOT load).
  * oracle: the worker's kernel check also runs l9_oracle.run (merged-export module oracle for every adapted module
    type through the installed hooks; compiled/CUDA-graph path vs eager path; adapter-off sensitivity; replay with
    changed adapter ids).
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
 dummy=DFlashProposer.dummy_run
 seqs=int(os.environ.get('SD_MAX_NUM_SEQS','12'));query_tokens=seqs*16
 class Projection:
  def __init__(self, weights, manager, max_tokens, rank):
   self.A=tuple(x[0].contiguous().bfloat16() for x in weights)
   self.B=tuple((2*x[1]).contiguous().bfloat16() for x in weights)
   self.sizes=tuple(b.shape[1] for b in self.B)
   self.manager=manager;self.rank=rank
   self.scratch=torch.empty(len(weights),max_tokens,rank,device=self.A[0].device,dtype=torch.float32)
  def apply(self,x,y):
   buf=self.scratch.view(-1)[:len(self.A)*x.shape[0]*self.rank].view(len(self.A),x.shape[0],self.rank)
   self.manager.add_shrink(buf,x,self.A,1.)
   self.manager.add_expand(y,buf,self.B,self.sizes,add_inputs=True)
   return y
 def adapters_on(manager,n):
  # A1: all-adapter metadata (ids 1,2,3 cycled) so that Punica launches -- and graph capture records -- its kernels
  ids=tuple(1+i%3 for i in range(max(1,int(n))))
  with torch.inference_mode():
   manager.update_metadata(LoRAMapping(ids,ids,is_prefill=True),[1,2,3],3,151936)
  assert not bool(manager.token_mapping_meta.no_lora_flag_cpu.item()),'A1: Punica adapter metadata inactive'
 def loaded(self,*a,**kw):
  result=load(self,*a,**kw)
  dev=self.model.fc.weight.device
  saved=torch.load(os.environ['SD_BODY_BANK'],map_location=dev,weights_only=True)
  rank=int(saved['rank'])
  assert saved['domains']==['math','kicad','nanocoder'] and saved['alpha']==2*rank
  cfg=LoRAConfig(max_loras=3,max_lora_rank=rank,max_cpu_loras=3)
  self.sd_body_context=PunicaWrapperGPU(8192,seqs,dev,lora_config=cfg)
  self.sd_body_query=PunicaWrapperGPU(query_tokens,seqs,dev,lora_config=cfg)
  for pm in [self.sd_body_context,self.sd_body_query]:adapters_on(pm,3)
  self.sd_body_projections={};ctx=[]
  for i,layer in enumerate(self.model.layers):
   def pair(name):
    v=saved['layers'][str(i)][name];return v['A'],v['B']
   for attr,names in [('self_attn.qkv_proj',['q_proj','k_proj','v_proj']),('self_attn.o_proj',['o_proj']),('mlp.gate_up_proj',['gate_proj','up_proj']),('mlp.down_proj',['down_proj'])]:
    obj=layer
    for part in attr.split('.'):obj=getattr(obj,part)
    proj=Projection([pair(n) for n in names],self.sd_body_query,query_tokens,rank)
    orig=obj.forward
    def forward(x,*args,_original=orig,_proj=proj,**kwargs):
     out,bias=_original(x,*args,**kwargs)
     return _proj.apply(x,out),bias
    obj.forward=forward
    self.sd_body_projections[f'{i}.{attr}']=proj
   ctx.extend([pair('k_proj'),pair('v_proj')])
  self.sd_body_context_projection=Projection(ctx,self.sd_body_context,8192,rank)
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
  self.sd_body_rank=rank
  return result
 def setactive(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw):
  result=active(self,prompt_lora_mapping,token_lora_mapping,lora_requests,*a,**kw)
  d=getattr(getattr(self,'drafter',None),'model',None)
  if d is not None and hasattr(d,'sd_body_context'):
   d.sd_body_context.update_metadata(LoRAMapping(tuple(token_lora_mapping),tuple(prompt_lora_mapping),is_prefill=True),[1,2,3],3,151936)
  return result
 def setinputs(self,*a,**kw):
  bound=inspect.signature(inputs).bind(self,*a,**kw);cad=bound.arguments['cad']
  if not getattr(self,'sd_body_hooks_checked',False):
   assert hooks_compiled(self.model) is not False,'A1: the compiled drafter graph does not contain the body LoRA hooks (stale compile cache?)'
   self.sd_body_hooks_checked=True
  starts=cad.query_start_loc_cpu.tolist();mapping=self.model.sd_token_mapping
  ids=[mapping[int(x)] for x in starts[:-1]]
  assert len(ids)==cad.batch_size() and all(x in [1,2,3] for x in ids)
  query=tuple(x for x in ids for _ in range(16))
  self.model.sd_body_query.update_metadata(LoRAMapping(query,tuple(ids),is_prefill=True),[1,2,3],3,151936)
  return inputs(self,*a,**kw)
 def dummyrun(self,num_tokens,*a,**kw):
  d=getattr(self,'model',None)
  if d is not None and hasattr(d,'sd_body_query'):adapters_on(d.sd_body_query,min(int(num_tokens),self.max_query_tokens))
  return dummy(self,num_tokens,*a,**kw)
 Draft.load_weights=loaded;Runner._set_active_loras=setactive;DFlashProposer.set_inputs_first_pass=setinputs
 DFlashProposer.dummy_run=dummyrun
 install_oracle()

def hooks_compiled(draft):
 """A1: does the drafter forward that vLLM executes contain the body hooks? True: eager forward (compile mode 0/2;
 the Python forward calls the patched modules) or an AOT-compiled/loaded drafter function whose source_info lists
 this module among its inlined sources (the record vLLM's _verify_source_unchanged checks on every AOT load; the
 2026-11-07 dry mapped cell failed exactly there with KeyError 'l9_body_runtime'). False: compiled without the hooks.
 None: undetermined (no AOT function to inspect; l9_oracle O2 decides). compilation_config.traced_files is NOT
 usable: VllmBackend clears it after hashing."""
 m=getattr(draft,'model',None)
 if m is None or getattr(m,'do_not_compile',True):return True
 fn=getattr(m,'aot_compiled_fn',None)
 if fn is None or not hasattr(fn,'source_info'):return None
 try:return 'l9_body_runtime' in {getattr(x,'module',None) for x in fn.source_info().inlined_sources}
 except Exception:return None

def install_oracle():
 """A1: extend the paper worker's kernel check (batch_worker.BatchWorker, unchanged file) with l9_oracle.run."""
 import batch_worker
 W=batch_worker.BatchWorker
 if getattr(W,'sd_l9_oracle_installed',False):return
 base=W.sd_kernel_check
 def sd_kernel_check(self):
  result=base(self)
  import l9_oracle
  extra=l9_oracle.run(self)
  return dict(result,passed=bool(result.get('passed')) and bool(extra.get('passed')),l9_oracle=extra)
 W.sd_kernel_check=sd_kernel_check;W.sd_l9_oracle_installed=True
