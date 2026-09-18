"""Pre-RMSNorm intervention at fc output. Both hook controls do two matmuls."""
import os
import torch
from safe_benchmark_worker import SafeWorker
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
from probes import radial
_original=DFlashQwen3ForCausalLM.__init__
def init(self,*args,**kwargs):
 _original(self,*args,**kwargs)
 path=os.environ.get('SD_FIVEW_HOOK')
 if not path:return
 payload=torch.load(path,weights_only=True,map_location='cpu');fc=self.model.fc
 fc.register_buffer('probe_native',payload['native_fc'].to(fc.weight),persistent=False)
 mode=payload['mode']
 def hook(module,inputs,output):
  z=output[0] if isinstance(output,tuple) else output
  z0=torch.nn.functional.linear(inputs[0],module.probe_native).float();delta=z.float()-z0
  r=radial(delta,z0)
  result={'full':lambda:z0+delta,'native':lambda:z0,'radial':lambda:z0+r,'perpendicular':lambda:z0+delta-r}[mode]().to(z.dtype)
  return (result,*output[1:]) if isinstance(output,tuple) else result
 fc.register_forward_hook(hook)
DFlashQwen3ForCausalLM.__init__=init
class ProbeWorker(SafeWorker):
 pass
