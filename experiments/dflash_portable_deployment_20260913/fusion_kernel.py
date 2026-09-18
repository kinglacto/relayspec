"""Grouped full fusion: sorted token indices; resident expert matrices; no CPU swaps.
Custom kernel, not an upstream vLLM API. Requires numerical/graph/performance gates.
"""
import torch
import triton
import triton.language as tl
@triton.jit
def _fuse(X,W,IDX,COUNTS,START,Y,K:tl.constexpr,N:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=64,BK:tl.constexpr=64):
 group=tl.program_id(2);mb=tl.program_id(0);nb=tl.program_id(1)
 count=tl.load(COUNTS+group)
 if mb*BM<count:
  local=mb*BM+tl.arange(0,BM);off=tl.load(START+group)
  ids=tl.load(IDX+off+local,local<count,other=0)
  cols=nb*BN+tl.arange(0,BN);kk=tl.arange(0,BK)
  acc=tl.zeros((BM,BN),tl.float32)
  for block in range(tl.cdiv(K,BK)):
   k=block*BK+kk
   x=tl.load(X+ids[:,None]*K+k[None,:],(local[:,None]<count)&(k[None,:]<K),other=0)
   w=tl.load(W+group*N*K+cols[None,:]*K+k[:,None],(cols[None,:]<N)&(k[:,None]<K),other=0)
   acc+=tl.dot(x,w)
  tl.store(Y+ids[:,None]*N+cols[None,:],acc,(local[:,None]<count)&(cols[None,:]<N))
def fused_bank(h,bank,group_ids):
 assert h.is_cuda and h.is_contiguous() and bank.is_contiguous()
 assert h.dtype==bank.dtype==torch.bfloat16 and bank.shape[0] in [3,4]
 assert group_ids.shape==(h.shape[0],)
 _,idx=torch.sort(group_ids,stable=True)
 counts=torch.stack([(group_ids==i).sum() for i in range(bank.shape[0])]).to(torch.int32)
 starts=counts.cumsum(0)-counts
 out=torch.empty((h.shape[0],bank.shape[1]),device=h.device,dtype=h.dtype)
 _fuse[(triton.cdiv(h.shape[0],16),triton.cdiv(bank.shape[1],64),bank.shape[0])](h,bank,idx,counts,starts,out,h.shape[1],bank.shape[1])
 return out
