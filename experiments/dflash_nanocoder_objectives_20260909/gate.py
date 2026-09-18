"""Bounded coverage, manual CE, chunk gradients and long-context validation."""
from model import *
from dense import install, chunks
from objectives import configure

def coverage():
    cases=[]
    for lengths in [[2],[15],[16],[17],[121],[16384],[2,145],[195,16]]:
        m=torch.zeros(len(lengths),max(lengths)+7)
        for i,n in enumerate(lengths):m[i,7:7+n]=1
        plan,total=chunks(m)
        seen=[[] for _ in lengths]
        for aa,kk,den,end in plan:
            for i,n in enumerate(lengths):
                for a in aa[i][kk[i]].tolist():seen[i]+=list(range(a+1,min(a+16,7+n)))
        assert all(x==list(range(8,7+n)) for x,n in zip(seen,lengths))
        assert total==sum(n-1 for n in lengths)
        cases.append({'lengths':lengths,'labels':total,'exact_once':True})
    for m in [torch.tensor([[0.,1.,0.,1.]]),torch.tensor([[0.,1.]])]:
        try:chunks(m)
        except AssertionError:pass
        else:raise AssertionError('Malformed/too-short mask accepted')
    return cases

def compute(raw, ids, h, mask, size, manual=False, autocast=True):
    raw.zero_grad(set_to_none=True);plan,total=chunks(mask,size);num=0.;denominator=0.;checked=[]
    for aa,kk,den,end in plan:
        raw.dense_anchors=aa;raw.dense_keep=kk
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=autocast):
            loss,_,metrics=raw(ids[:,:end],h[:,:end],mask[:,:end],collect_detailed_metrics=False)
        assert float(metrics['loss_terms'][1])>0 and torch.isfinite(loss)
        weight=float(metrics['loss_terms'][1])
        if manual:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=autocast):
                _,_,hidden=raw._forward_draft_blocks(ids[:,:end],h[:,:end],mask[:,:end])
                logits=raw.lm_head(hidden).float().reshape(ids.shape[0],aa.shape[1],16,-1)
                idx=aa[:,:,None]+torch.arange(16,device='cuda')[None,None]
                valid=kk[:,:,None]&(idx<end)&(torch.arange(16,device='cuda')[None,None]>0)
                safe=idx.clamp(max=end-1)
                labels=torch.gather(ids[:,:end,None].expand(-1,-1,aa.shape[1]).transpose(1,2),2,safe)
                lm=torch.gather(mask[:,:end,None].expand(-1,-1,aa.shape[1]).transpose(1,2),2,safe)
                valid=valid&(lm>0)
                ce=F.cross_entropy(logits.flatten(0,2),labels.flatten(),reduction='none').reshape_as(labels)
                weights=valid.float()
                if raw.loss_decay_gamma is not None:weights*=torch.exp(-(torch.arange(16,device='cuda')-1).clamp(min=0)/7)
                else:
                    correct=(logits.argmax(-1)==labels)|~valid
                    before=torch.cat([torch.ones_like(correct[...,:1]),correct[...,:-1]],-1)
                    weights*=before.long().cumprod(-1)
                ref=(ce*weights).sum()/weights.sum()
                assert abs(float(weights.sum())-weight)<1e-4
                assert int(valid.sum())==den
                assert abs(float(ref)-float(loss))<.005,(float(ref),float(loss))
                checked.append({'labels':den,'canonical_ce':float(loss),'manual_ce':float(ref)})
        (loss*(weight/total)).backward();num+=float(loss.detach())*weight;denominator+=weight
    g=torch.cat([p.grad.flatten() for p in raw.parameters() if p.requires_grad]).float()
    assert torch.isfinite(g).all() and g.norm()>0
    return num/denominator,g*total/denominator,checked


if __name__=='__main__':
 from torch.nn.attention import sdpa_kernel,SDPBackend
 torch.backends.cuda.matmul.allow_tf32=False
 cases=coverage();raw,_=build('fusion_r56');install(raw);raw.float()
 raw.draft_model.load_state_dict(torch.load(R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt',weights_only=True),strict=False)
 shard=torch.load(R/'features/expanded/00000.pt',weights_only=True,mmap=True)
 i=max(range(32),key=lambda i:len(shard['rows'][i]['output_ids']))
 row=shard['rows'][i];p=len(row['prompt_token_ids']);n=p+145
 ids=torch.tensor(row['full_ids'][:n],device='cuda')[None];h=shard['features'][i][:n].cuda().float()[None];m=torch.zeros_like(ids,dtype=torch.float);m[:,p:]=1
 records=[]
 for objective in ['decay7','auf']:
  configure(raw,objective)
  with sdpa_kernel(SDPBackend.MATH):
   a,ga,manual=compute(raw,ids,h,m,16,True,False)
   b,gb,_=compute(raw,ids,h,m,4,False,False)
  rel=float((ga-gb).norm()/ga.norm())
  assert abs(a-b)<1e-5 and rel<1e-4,(objective,a,b,rel)
  records.append(dict(objective=objective,loss=a,chunked_loss=b,gradient_relative_error=rel,manual=manual))
 # All correct; first/middle/last failure; padding does not terminate support.
 patterns=[[1]*16,[1,0]+[1]*14,[1]*8+[0]+[1]*7,[1]*15+[0]]
 supports=[]
 for x in patterns:
  correct=torch.tensor(x,dtype=torch.bool);before=torch.cat([torch.ones(1,dtype=torch.bool),correct[:-1]])
  got=before.long().cumprod(-1);first=next((i for i,v in enumerate(x) if not v),15)
  want=torch.tensor([int(i<=first) for i in range(16)])
  assert torch.equal(got,want);supports.append(got.tolist())
 put(R/'validation/gate.json',dict(passed=True,coverage=cases,objectives=records,synthetic_supports=supports,contract='Formula adaptation AUF; pinned upstream decay; full-vocabulary independent CE, FP32 full vs chunk gradients.'))
