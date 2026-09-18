import torch,json,importlib
from safetensors import safe_open
from math_pipeline_r2 import ADAPTER,R,put
mod=importlib.import_module('vllm.lora.ops.triton_ops.lora_shrink_op');original=mod.get_lora_op_configs
with safe_open(ADAPTER/'adapter_model.safetensors',framework='pt') as f:
 name=next(k for k in f.keys() if 'layers.0.' in k and 'q_proj.lora_A' in k);a=f.get_tensor(name).cuda().to(torch.bfloat16)[None,None].contiguous()
torch.manual_seed(42);base=torch.randn(1,a.shape[-1],device='cuda',dtype=torch.bfloat16);results=[]
for fixed in [False,True]:
 def config(*args,**kwargs):
  c=dict(original(*args,**kwargs))
  if fixed:c['split_k']=1
  return c
 mod.get_lora_op_configs=config
 for m in [1,16,32,64,256]:
  x=base.repeat(m,1);out=torch.empty(1,m,32,device='cuda',dtype=torch.float32)
  mapping=torch.zeros(m,device='cuda',dtype=torch.int32);indices=torch.arange(m,device='cuda',dtype=torch.int32)
  sizes=torch.tensor([m,0],device='cuda',dtype=torch.int32);starts=torch.tensor([0,m,m],device='cuda',dtype=torch.int32);ids=torch.tensor([0,-1],device='cuda',dtype=torch.int32)
  saved=[]
  for _ in range(30):
   mod._lora_shrink(x,[a],out,mapping,indices,sizes,starts,ids,torch.tensor([False]),torch.tensor([1]),1.0);torch.cuda.synchronize();saved.append(out[0,0].clone())
  z=torch.stack(saved);reference=(base.float()@a[0,0].float().T)[0]
  results.append({'fixed_split_k':fixed,'batch':m,'config':config('shrink',max_loras=2,batch=m,hidden_size=a.shape[-1],rank=32,num_slices=1),'repeat_max_abs':(z-z[:1]).abs().max().item(),'fp32_reference_max_abs':(z-reference).abs().max().item(),'first_output':z[0].tolist()})
put(R/'validation/lora_kernel_probe.json',results);print(json.dumps(results),flush=True)
