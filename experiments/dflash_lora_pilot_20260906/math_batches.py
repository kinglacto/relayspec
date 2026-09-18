import torch
def batches(items,batch,seed):
 """One-example mixing buffer bounded by batch plus one sequence; each example mass=1."""
 g=torch.Generator().manual_seed(seed);xs=[];ys=[];ws=[];n=0
 for _,x,y,*_ in items:
  ix=torch.randperm(len(x),generator=g);x=x[ix];y=y[ix];w=torch.full((len(x),),1/len(x))
  xs.append(x);ys.append(y);ws.append(w);n+=len(x)
  if n>=batch:
   x=torch.cat(xs);y=torch.cat(ys);w=torch.cat(ws)
   while len(x)>=batch:
    yield x[:batch],y[:batch],w[:batch]
    x=x[batch:];y=y[batch:];w=w[batch:]
   xs=[x];ys=[y];ws=[w];n=len(x)
 if n:yield torch.cat(xs),torch.cat(ys),torch.cat(ws)
