"""Graph-compatible pre-RMSNorm constant radial/tangent counterfactuals."""
def install():
 import torch,os,functools
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as C
 init0=C.__init__;combine0=C.combine_hidden_states
 @functools.wraps(init0)
 def init(self,*args,**kwargs):
  init0(self,*args,**kwargs)
  path=os.environ.get('SD_BIAS_FILE')
  if path:
   b=torch.load(path,weights_only=True,map_location='cpu');assert b.shape==(2560,) and torch.isfinite(b).all()
   self.register_buffer('sd_probe_bias',b.to(device=self.model.fc.weight.device,dtype=torch.float32),persistent=False)
   self.sd_probe_mode=os.environ.get('SD_PROBE_MODE','constant')
 def combine(self,h):
  out=combine0(self,h)
  if not hasattr(self,'sd_probe_bias'):return out
  u=out.float();b=self.sd_probe_bias
  if self.sd_probe_mode in ['radial','tangent']:
   radial=(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u
   b=radial if self.sd_probe_mode=='radial' else b-radial
  return (u+b).to(out.dtype)
 C.__init__=init;C.combine_hidden_states=combine
