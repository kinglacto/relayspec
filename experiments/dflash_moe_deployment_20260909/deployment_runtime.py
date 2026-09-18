"""One outstanding request per worker; target-ID routing never changes the target.
Static selection folds resident small factors into a fixed-address projection;
mixture mode reads a GPU target-ID selector so CUDA graphs see route changes.
"""
def install():
 import torch,os,functools
 from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as C
 from mixture import InterfaceMixture
 init=C.__init__;combine=C.combine_hidden_states;load=C.load_weights
 @functools.wraps(init)
 def initialize(self,*a,**kw):
  init(self,*a,**kw);mode=os.environ.get('SD_SERVE_MODE','native');self.sd_serve_mode=mode;self.sd_active_domain=-1
  torch.backends.cuda.matmul.allow_tf32=False
  if mode in ['select','router','scratch']:
   bank=torch.load(os.environ['SD_EXPERT_BANK'],weights_only=True,map_location=self.model.fc.weight.device)
   self.sd_mixture=InterfaceMixture(self.model.fc.weight,bank,False)
   if mode in ['router','scratch']:
    saved=torch.load(os.environ['SD_MIXTURE_CHECKPOINT'],weights_only=True,map_location=self.model.fc.weight.device);missing=self.sd_mixture.load_state_dict(saved,strict=False);assert missing.missing_keys==['base'] and not missing.unexpected_keys
    self.sd_mixture.A.data=self.sd_mixture.A.data.bfloat16();self.sd_mixture.B.data=self.sd_mixture.B.data.bfloat16()
    self.sd_mixture.base=self.model.fc.weight.detach()
   else:self.register_buffer('sd_workspace',torch.empty_like(self.model.fc.weight,dtype=torch.float32),persistent=False)
   self.sd_mixture.requires_grad_(False);self.sd_mixture.eval()
 def combined(self,h):
  if self.sd_serve_mode in ['router','scratch']:return self.sd_mixture(h)
  return combine(self,h)
 def loaded(self,*a,**kw):
  result=load(self,*a,**kw)
  if self.sd_serve_mode=='select':self.sd_mixture.base.copy_(self.model.fc.weight)
  self.sd_base_filled=True
  return result
 C.__init__=initialize;C.combine_hidden_states=combined;C.load_weights=loaded
