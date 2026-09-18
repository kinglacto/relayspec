"""Constant pre-RMS fusion correction, custom vLLM hook; graph-compatible."""
def install():
 import torch,os,functools
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as C
 original_init=C.__init__;original_combine=C.combine_hidden_states
 @functools.wraps(original_init)
 def init(self,*a,**kw):
  original_init(self,*a,**kw)
  path=os.environ.get('SD_BIAS_FILE')
  if path:
   b=torch.load(path,weights_only=True,map_location='cpu');assert b.shape==(2560,) and torch.isfinite(b).all()
   self.register_buffer('sd_bias',b.to(device=self.model.fc.weight.device,dtype=torch.float32),persistent=False)
 def combine(self,h):
  out=original_combine(self,h)
  return (out.float()+self.sd_bias).to(out.dtype) if hasattr(self,'sd_bias') else out
 C.__init__=init;C.combine_hidden_states=combine
