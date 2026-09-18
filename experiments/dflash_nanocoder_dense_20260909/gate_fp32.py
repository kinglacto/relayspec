"""Resolve bounded BF16 chunk-order differences using FP32 math attention."""
from gate import *
from torch.nn.attention import sdpa_kernel, SDPBackend
torch.backends.cuda.matmul.allow_tf32=False
raw,_=build('fusion_r56');install(raw);raw.float()
raw.draft_model.load_state_dict(torch.load(R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt',weights_only=True),strict=False)
shard=torch.load(R/'features/expanded/00000.pt',weights_only=True,mmap=True)
i=max(range(32),key=lambda i:len(shard['rows'][i]['output_ids']))
row=shard['rows'][i];p=len(row['prompt_token_ids']);n=p+145
ids=torch.tensor(row['full_ids'][:n],device='cuda')[None];h=shard['features'][i][:n].cuda().float()[None];m=torch.zeros_like(ids,dtype=torch.float);m[:,p:]=1
with sdpa_kernel(SDPBackend.MATH):
    a,ga,_=compute(raw,ids,h,m,16,True,False)
    b,gb,_=compute(raw,ids,h,m,4,False,False)
rel=float((ga-gb).norm()/ga.norm())
assert abs(a-b)<1e-5 and rel<1e-4,(a,b,rel)
put(R/'validation/fp32.json',{'passed':True,'whole_ce':a,'chunked_ce':b,'gradient_relative_error':rel,'interpretation':'FP32 math-attention agreement validates chunk normalization/truncation; bounded BF16 differences are numerical rather than missing labels or altered masks.'})
