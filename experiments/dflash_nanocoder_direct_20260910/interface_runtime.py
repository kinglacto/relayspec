"""Graph-compatible nonlinear context residual over canonical vLLM DFlash."""
def install():
 import torch,os,functools
 from torch.nn import functional as F
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as C
 init0=C.__init__;combine0=C.combine_hidden_states
 @functools.wraps(init0)
 def init(self,*a,**kw):
  init0(self,*a,**kw)
  path=os.environ.get('SD_DIRECT_MLP')
  if path:
   x=torch.load(path,weights_only=True,map_location='cpu');assert x['activation']=='silu' and x['A'].shape==(56,12800) and x['B'].shape==(2560,56)
   for k in ['A','B']:self.register_buffer('direct_'+k,x[k].to(device=self.model.fc.weight.device,dtype=torch.bfloat16),persistent=False)
 def combine(self,h):
  y=combine0(self,h)
  if hasattr(self,'direct_A'):y=y+F.linear(F.silu(F.linear(h,self.direct_A)),self.direct_B)
  return y
 C.__init__=init;C.combine_hidden_states=combine
