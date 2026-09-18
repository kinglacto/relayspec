from model import *
from dense import install,chunks
from objectives import configure
from gate_helpers import coverage,compute
from torch.nn.attention import sdpa_kernel,SDPBackend
records=[]
coverage_cases=coverage()
s=torch.load(R/'features/check/00000.pt',weights_only=True,mmap=True)
row=s['rows'][0];start=len(row['prompt_token_ids']);end=min(len(row['full_ids']),start+49)
for kind in VARIANTS:
 torch.manual_seed(42);raw,cfg=build(kind);install(raw);configure(raw,'auf');raw.float()
 ids=torch.tensor(row['full_ids'][:end],device='cuda')[None];h=s['features'][0][:end].cuda().float()[None];mask=torch.zeros_like(ids,dtype=torch.float);mask[:,start:]=1
 with sdpa_kernel(SDPBackend.MATH):
  loss,g,manual=compute(raw,ids,h,mask,16,True,False)
  loss2,g2,_=compute(raw,ids,h,mask,2,False,False)
 err=float((g-g2).norm()/g.norm());assert abs(loss-loss2)<1e-5 and err<1e-4
 names=[n for n,p in raw.draft_model.named_parameters() if p.requires_grad]
 assert names and all('.lora_' in n for n in names)
 if kind=='draft_r32':assert all(not n.startswith('fc.') for n in names)
 else:assert all(n.startswith('fc.') for n in names)
 records.append({'architecture':kind,'trainable_parameters':sum(p.numel() for p in raw.parameters() if p.requires_grad),'modules':names,'manual_loss_checks':manual,'chunk_gradient_relative_error':err})
 del raw,g,g2,ids,h,mask;torch.cuda.empty_cache()
put(R/'validation/architectures.json',{'passed':True,'coverage':coverage_cases,'architectures':records,'initialization':'fresh native drafter plus randomA/zeroB; no continued CodeAlpaca checkpoint'})
print('ARCHITECTURE_GATE_PASS',[(x['architecture'],x['trainable_parameters']) for x in records])
