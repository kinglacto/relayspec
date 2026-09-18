from common import *
import torch,types
import intervention_runtime
intervention_runtime.install()
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM as C
class FC:
 input_size=12800
 def __call__(self,h):return h[...,:2560]
x=torch.randn(7,12800,dtype=torch.bfloat16);x[0]=0;b=torch.randn(2560);checks={}
for mode in ['constant','radial','tangent']:
 obj=types.SimpleNamespace(model=types.SimpleNamespace(use_aux_hidden_state=True,fc=FC()),sd_probe_bias=b,sd_probe_mode=mode)
 y=C.combine_hidden_states(obj,x);u=x[:,:2560].float()
 rad=(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u
 delta=b if mode=='constant' else rad if mode=='radial' else b-rad
 expected=(u+delta).bfloat16();assert torch.equal(y,expected),(mode,(y-expected).abs().max())
 # vLLM also accepts a squeezed one-token input.
 assert torch.equal(C.combine_hidden_states(obj,x[1]),expected[1]);checks[mode]=True
obj=types.SimpleNamespace(model=types.SimpleNamespace(use_aux_hidden_state=True,fc=FC()))
assert torch.equal(C.combine_hidden_states(obj,x),x[:,:2560])
put(R/'validation/runtime_algebra.json',{'passed':True,'modes':checks,'zero_input':True,'no_bias_native_identity':True,'batched_and_squeezed':True,'source_sha256':sha(R/'intervention_runtime.py')})
print('RUNTIME_ALGEBRA_PASSED',flush=True)
