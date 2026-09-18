"""Bounded coverage, manual CE, chunk gradients and long-context validation."""
from model import *
from dense import install, chunks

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
    raw.zero_grad(set_to_none=True);plan,total=chunks(mask,size);num=0.;checked=[]
    for aa,kk,den,end in plan:
        raw.dense_anchors=aa;raw.dense_keep=kk
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=autocast):
            loss,_,metrics=raw(ids[:,:end],h[:,:end],mask[:,:end],collect_detailed_metrics=False)
        assert int(metrics['loss_terms'][1])==den and torch.isfinite(loss)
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
                ref=(ce*valid).sum()/valid.sum()
                assert int(valid.sum())==den
                assert abs(float(ref)-float(loss))<.005,(float(ref),float(loss))
                checked.append({'labels':den,'canonical_ce':float(loss),'manual_ce':float(ref)})
        (loss*(den/total)).backward();num+=float(loss.detach())*den/total
    g=torch.cat([p.grad.flatten() for p in raw.parameters() if p.requires_grad]).float()
    assert torch.isfinite(g).all() and g.norm()>0
    return num,g,checked

if __name__=='__main__':
    cases=coverage();raw,_=build('fusion_r56');install(raw)
    initial=R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt'
    raw.draft_model.load_state_dict(torch.load(initial,weights_only=True),strict=False)
    shard=torch.load(R/'features/expanded/00000.pt',weights_only=True,mmap=True)
    choices=[min(range(32),key=lambda i:len(shard['rows'][i]['output_ids'])),max(range(32),key=lambda i:len(shard['rows'][i]['output_ids']))]
    records=[]
    for i in choices:
        row=shard['rows'][i];p=len(row['prompt_token_ids']);n=min(len(row['full_ids']),p+145)
        ids=torch.tensor(row['full_ids'][:n],device='cuda')[None];h=shard['features'][i][:n].cuda()[None];m=torch.zeros_like(ids,dtype=torch.float);m[:,p:]=1
        a,ga,manual=compute(raw,ids,h,m,16,True);b,gb,_=compute(raw,ids,h,m,4)
        rel=float((ga-gb).norm()/ga.norm());assert abs(a-b)<.005 and rel<.03,(a,b,rel)
        records.append({'group_id':row['group_id'],'response_tokens':n-p,'whole_ce':a,'chunked_ce':b,'gradient_relative_error':rel,'manual':manual})
    # Full-length forward/backward with all dense labels, including its tail.
    i=choices[-1];row=shard['rows'][i];ids=torch.tensor(row['full_ids'],device='cuda')[None];h=shard['features'][i].cuda()[None];m=torch.zeros_like(ids,dtype=torch.float);m[:,len(row['prompt_token_ids']):]=1
    t=time.perf_counter();loss,grad,_=compute(raw,ids,h,m,8)
    put(R/'validation/gate.json',{'passed':True,'coverage_cases':cases,'references':records,'long_case':{'group_id':row['group_id'],'response_tokens':len(row['output_ids']),'supervised_tokens':len(row['output_ids'])-1,'loss':loss,'seconds':time.perf_counter()-t},'contract':'Custom tiled anchor selection and weighted chunk accumulation; unchanged upstream DFlash forward/masks/labels/CE.'})
