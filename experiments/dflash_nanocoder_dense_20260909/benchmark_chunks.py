"""Bounded chunk-size timing; same dense objective and fixed checkpoint."""
from gate import *
raw,_=build('fusion_r56');install(raw)
raw.draft_model.load_state_dict(torch.load(R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt',weights_only=True),strict=False)
s=torch.load(R/'features/expanded/00000.pt',weights_only=True,mmap=True)
i=max(range(32),key=lambda i:len(s['rows'][i]['output_ids']));row=s['rows'][i]
ids=torch.tensor(row['full_ids'],device='cuda')[None];h=s['features'][i].cuda()[None];m=torch.zeros_like(ids,dtype=torch.float);m[:,len(row['prompt_token_ids']):]=1
rows=[]
for size in [32,64]:
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
    loss,g,_=compute(raw,ids,h,m,size)
    torch.cuda.synchronize()
    rows.append({'chunk_blocks':size,'seconds':time.perf_counter()-t,'loss':loss,'peak_bytes':torch.cuda.max_memory_allocated()})
assert abs(rows[0]['loss']-rows[1]['loss'])<.01
put(R/'validation/chunk_timing.json',{'passed':True,'response_tokens':len(row['output_ids']),'rows':rows})
