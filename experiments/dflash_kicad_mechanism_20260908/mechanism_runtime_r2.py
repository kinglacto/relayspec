"""Declared mechanistic intervention: add a fixed vector before hidden_norm.
Every condition, including zero controls, executes the same addition.
"""
def install():
 import os,torch,functools
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
 cls=DFlashQwen3ForCausalLM
 init=cls.__init__;combine=cls.combine_hidden_states
 @functools.wraps(init)
 def new_init(self,*args,**kwargs):
  init(self,*args,**kwargs)
  bias=torch.load(os.environ['SD_CONTEXT_MEAN'],weights_only=True,map_location='cpu')
  assert bias.shape==(2560,) and torch.isfinite(bias).all()
  bias=bias*float(os.environ['SD_CONTEXT_SCALE'])
  self.register_buffer('sd_context_bias',bias.to(device=self.model.fc.weight.device,dtype=self.model.fc.weight.dtype),persistent=False)
 def new_combine(self,hidden_states):
  out=combine(self,hidden_states)
  assert isinstance(out,torch.Tensor)
  return out+self.sd_context_bias
 cls.__init__=new_init;cls.combine_hidden_states=new_combine
