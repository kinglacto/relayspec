"""Custom first-error-inclusive AUF for the pinned EAGLE3 recurrent path.
Frozen upstream inference model; no teacher refresh inside a speculative path.
"""
import os,sys,json,time,math,random,argparse,contextlib,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
ROOT=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/dflash_ready_20260913/compat/EAGLE'))
from eagle.model.ea_model import EaModel
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--gate',action='store_true');a=p.parse_args();domain=a.domain
rank=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1));torch.cuda.set_device(rank)
if world>1:dist.init_process_group('nccl')
torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
c=json.loads((ROOT/'experiments/dflash_ready_20260913/setup/qwen4b.json').read_text())
loader=EaModel.from_pretrained(base_model_path=str(ROOT/c['pair']/'target'),ea_model_path=str(ROOT/c['eagle']),total_token=60,depth=7,top_k=10,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':f'cuda:{rank}'}).eval()
draft=loader.ea_layer;del loader;torch.cuda.empty_cache()
for q in draft.parameters():q.requires_grad_(False)
class Maps(nn.Module):
 def __init__(self,base):
  super().__init__();self.register_buffer('base',base.detach().float());self.W=nn.Parameter(torch.eye(2560,device=base.device).expand(3,-1,-1).clone())
 def forward(self,h):
  hs=h.float().reshape(*h.shape[:-1],3,2560);mapped=torch.einsum('...id,iod->...io',hs,self.W).flatten(-2)
  return F.linear(mapped,self.base).to(h.dtype)
 def folded(self):return torch.cat([f@w for f,w in zip(self.base.chunk(3,1),self.W)],1)
draft.fc=Maps(draft.fc.weight);draft.eval();draft.tree_mask=None
mapping=(torch.arange(draft.config.draft_vocab_size,device=rank)+draft.d2t) if draft.config.vocab_size!=draft.config.draft_vocab_size else torch.arange(draft.config.vocab_size,device=rank)
inverse=torch.full((draft.config.vocab_size,),-1,device=rank,dtype=torch.long);inverse[mapping]=torch.arange(len(mapping),device=rank)
class Objective(nn.Module):
 def __init__(self,model):super().__init__();self.model=model
 def forward(self,features,ids,anchors):
  # At target index t, feature H[t] plus token x[t+1] predicts x[t+2].
  d=self.model;d.tree_mask=None
  h,kv=d(features[:,:-1],input_ids=ids[:,1:],use_cache=True)
  anchors=anchors.to(ids.device);sel=anchors-1;hidden=h[:,sel].transpose(0,1)
  # Each anchor follows a separate recurrent path. Future trunk keys are masked.
  caches=tuple(tuple(z.expand(len(sel),*z.shape[1:]) for z in pair) for pair in kv)
  prefix_length=h.shape[1];prefix_mask=torch.arange(prefix_length,device=ids.device)[None,:]<=sel[:,None]
  active=torch.ones(len(sel),dtype=torch.bool,device=ids.device);numerator=hidden.float().sum()*0;den=torch.zeros((),device=ids.device);oov_count=0;selected=0
  for depth in range(8):
   positions=anchors+depth+1;valid=positions<ids.shape[1];labels=ids[0,positions.clamp_max(ids.shape[1]-1)]
   logits=d.lm_head(d.norm(hidden[:,0])).float();small=inverse[labels];support=active&valid;represented=small>=0;lossmask=support&represented
   ce=F.cross_entropy(logits,small.clamp_min(0),reduction='none');numerator=numerator+(ce*lossmask).sum();den=den+lossmask.sum()
   oov_count+=int((support&~represented).sum().detach());selected+=int(support.sum().detach())
   correct=mapping[logits.detach().argmax(-1)]==labels
   active=support&correct
   if depth==7 or not active.any():break
   # Teacher tokens are used only on surviving paths, where they equal predictions.
   mask=torch.cat([prefix_mask,torch.ones(len(sel),depth+1,device=ids.device,dtype=torch.bool)],1)
   hidden,caches=d(hidden,input_ids=labels[:,None],past_key_values=caches,attention_mask=mask,position_ids=(anchors+depth)[:,None],use_cache=True)
  return numerator/den.clamp_min(1),dict(selected=selected,oov=oov_count,supervised=int(den.detach()))
model=Objective(draft);wrapped=DDP(model,device_ids=[rank],broadcast_buffers=False) if world>1 else model
# Reuse dense adapted EAGLE taps, paired record metadata, and exact original IDs.
cache=ROOT/'experiments/phase1_extensions_20260916/eagle/paired'/domain
files=sorted(cache.glob('*.pt'));assert len(files)==128
index=[(f,j) for f in files for j in range(32)];assert len(index)==4096
random.Random(42).shuffle(index)
if a.gate:
 sizes=[]
 for f in files:
  rr=torch.load(f,weights_only=True,mmap=True)['rows']
  sizes.extend((len(r['positions']),f,j) for j,r in enumerate(rr))
 extremes=[min(sizes,key=lambda v:v[0]),max(sizes,key=lambda v:v[0])]
 chosen=[(f,j) for _,f,j in extremes]
 index=chosen+[x for x in index if x not in chosen]
 # Detached prefix support retains the first failure and rejects later positions.
 correct=torch.tensor([[True,False,True],[False,True,True],[True,True,True]])
 support=torch.cat([torch.ones(3,1,dtype=torch.bool),correct[:,:-1]],1).int().cumprod(-1)
 assert support.tolist()==[[1,1,0],[1,0,0],[1,1,1]]
 print('GATE_LENGTH_EXTREMES',extremes[0][0],extremes[1][0],flush=True)
if not a.gate:assert json.loads((E/'validation'/f'{domain}.json').read_text())['passed']
record_cache={};tokens_cache={}
def example(f,j):
 if str(f) not in record_cache:
  record_cache.clear();record_cache[str(f)]=torch.load(f,weights_only=True,mmap=True)['rows']
 r=record_cache[str(f)][j];source=ROOT/r['source']
 if str(source) not in tokens_cache:
  tokens_cache.clear();tokens_cache[str(source)]=torch.load(source,weights_only=True,mmap=True)['rows']
 ids=tokens_cache[str(source)][r['source_row']]['full_ids'];assert len(ids)==len(r['positions'])
 return r,ids
opt=torch.optim.AdamW(draft.fc.parameters(),lr=1e-4,weight_decay=0,fused=True)
updates=2 if a.gate else 512;report=[];start=time.perf_counter();supervised=oov=0
for step in range(updates):
 opt.zero_grad(set_to_none=True);step_loss=0.0
 # Equal-example mean, global batch8. Sequential examples bound full-prefix graph memory.
 for micro in range(8//world):
  ix=step*8+rank*(8//world)+micro;r,ids=example(*index[ix]);n=len(ids);start_response=r['prompt_length']
  choices=list(range(start_response,n-1));rng=random.Random(42+ix);anchors=torch.tensor(sorted(rng.sample(choices,min(32,len(choices)))),device=rank)
  features=r['adapted'].to(device=rank,dtype=torch.bfloat16)[None];tokens=torch.tensor(ids,device=rank)[None]
  sync=wrapped.no_sync() if world>1 and micro<8//world-1 else contextlib.nullcontext()
  with sync:
   loss,stats=wrapped(features,tokens,anchors);assert torch.isfinite(loss);(loss/(8//world)).backward()
  step_loss+=float(loss.detach())/(8//world)
  supervised+=stats['supervised'];oov+=stats['oov'];del features,tokens,loss
 torch.nn.utils.clip_grad_norm_(draft.fc.parameters(),1,error_if_nonfinite=True)
 k=step+1;lr=1e-4*min(1,k/(.05*512))*.5*(1+math.cos(math.pi*max(0,(k-.05*512)/(.95*512))))
 for g in opt.param_groups:g['lr']=lr
 grad=float(draft.fc.W.grad.norm());opt.step()
 if rank==0 and (a.gate or k==1 or k%10==0 or k==512):
  torch.cuda.synchronize();rec=dict(mean_example_loss=step_loss,peak_gpu_bytes=torch.cuda.max_memory_allocated(),step=k,total=updates,seconds=time.perf_counter()-start,gradient_norm=grad,supervised=supervised,oov=oov,lr=lr);report.append(rec);dest=E/('gate' if a.gate else 'runs')/domain;dest.mkdir(parents=True,exist_ok=True);(dest/'progress.json').write_text(json.dumps(rec));print(rec,flush=True)
if world>1:dist.barrier()
if rank==0:
 dest=E/('gate' if a.gate else 'runs')/domain;dest.mkdir(parents=True,exist_ok=True)
 torch.save({'maps':draft.fc.W.detach().cpu(),'folded':draft.fc.folded().detach().cpu()},dest/'mapper.pt')
 from safetensors.torch import load_file,save_file
 state=load_file(str(ROOT/c['eagle']/'model.safetensors'));state['fc.weight']=draft.fc.folded().detach().cpu().to(torch.bfloat16).contiguous();export=dest/'export';export.mkdir(exist_ok=True);save_file(state,str(export/'model.safetensors'));(export/'config.json').write_bytes((ROOT/c['eagle']/'config.json').read_bytes())
 (dest/'summary.json').write_text(json.dumps(dict(domain=domain,gate=a.gate,examples=updates*8,epochs=1,lr=1e-4,trainable_parameters=draft.fc.W.numel(),training_seconds=time.perf_counter()-start,world_size=world,history=report,loss='custom EAGLE autoregressive AUF, first error inclusive, eight-step path, 32 anchors; OOV first-error terminates path with no trainable CE term',reduction='equal-example mean; global batch8',seed=42,initializer='identity'),indent=2))
if world>1:dist.destroy_process_group()
