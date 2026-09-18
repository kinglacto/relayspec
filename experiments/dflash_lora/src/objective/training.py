"""Interface-only versus drafter-LoRA adaptation using unchanged SpecForge DFlash loss."""
import argparse,json,time,math,random,copy
from common import *
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save_file

class MappedFusion(nn.Module):
 def __init__(self,fc):
  super().__init__();self.register_buffer('weight',fc.weight.detach().clone())
  self.maps=nn.Parameter(torch.eye(2560,dtype=torch.float32).repeat(5,1,1))
 def forward(self,x):
  return F.linear(torch.cat([F.linear(t,w) for t,w in zip(x.split(2560,dim=-1),self.maps)],dim=-1),self.weight)
 def folded(self):
  return torch.cat([w.float()@m.float() for w,m in zip(self.weight.split(2560,dim=1),self.maps)],dim=1).to(torch.bfloat16)

def build(kind):
 DFlash,Online,_=load_upstream()
 from transformers import Qwen3Config
 cfg=Qwen3Config.from_pretrained(PAIR/'draft');cfg._attn_implementation='sdpa'
 draft=DFlash(cfg).to(dtype=torch.bfloat16)
 w=load_file(PAIR/'draft/model.safetensors');draft.load_state_dict(w,strict=True);draft.requires_grad_(False)
 if kind=='mapper':draft.fc=MappedFusion(draft.fc)
 elif kind=='lora':
  from peft import LoraConfig,inject_adapter_in_model
  inject_adapter_in_model(LoraConfig(r=112,lora_alpha=112,lora_dropout=0,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']),draft)
  for p in draft.parameters():
   if p.requires_grad:p.data=p.data.float()
 elif kind!='original':raise ValueError(kind)
 idx=json.loads((PAIR/'target/model.safetensors.index.json').read_text())['weight_map']
 with safe_open(PAIR/'target'/idx['model.embed_tokens.weight'],framework='pt') as f:weight=f.get_tensor('model.embed_tokens.weight')
 embed=nn.Embedding.from_pretrained(weight,freeze=True)
 head=nn.Linear(weight.shape[1],weight.shape[0],bias=False,dtype=weight.dtype);head.weight=embed.weight
 wrapper=Online(draft,head,embed,mask_token_id=151669,block_size=16,attention_backend='sdpa',num_anchors=8,loss_decay_gamma=None,objective_chunk_blocks=2,loss_type='dflash')
 return wrapper.cuda(),cfg

def shard_batches(tag,epoch,batch=2,max_examples=None):
 paths=sorted((R/'features'/tag).glob('*.pt'));rng=random.Random(42+epoch);rng.shuffle(paths);seen=0
 for path in paths:
  s=torch.load(path,weights_only=True,mmap=True)
  indices=list(range(len(s['rows'])));rng.shuffle(indices)
  # Local length bucketing limits padding while changing pairings each epoch.
  indices=sorted(indices,key=lambda i:len(s['rows'][i]['full_ids'])//64)
  for start in range(0,len(indices),batch):
   ii=indices[start:start+batch]
   if max_examples is not None:ii=ii[:max(0,max_examples-seen)]
   if not ii:return
   data=[s['rows'][i] for i in ii];S=max(len(x['full_ids']) for x in data)
   ids=torch.zeros((len(ii),S),dtype=torch.long);h=torch.zeros((len(ii),S,12800),dtype=torch.bfloat16);mask=torch.zeros((len(ii),S))
   for j,(i,x) in enumerate(zip(ii,data)):
    n=len(x['full_ids']);ids[j,:n]=torch.tensor(x['full_ids']);h[j,:n]=s['features'][i];mask[j,len(x['prompt_token_ids']):n]=1
   assert all((mask[:,1:]*mask[:,:-1]).sum(-1)>0)
   seen+=len(ii);yield ids.cuda(),h.cuda(),mask.cuda()

def export(model,cfg,kind,dst):
 draft=model.draft_model
 if kind=='mapper':
  state={k:v.detach().cpu().contiguous() for k,v in draft.state_dict().items() if not k.startswith('fc.')};state['fc.weight']=draft.fc.folded().detach().cpu().contiguous()
 elif kind=='lora':
  from peft.tuners.lora.layer import LoraLayer
  # Keep the trained module usable for checks; form the merged checkpoint directly.
  state={}
  for k,v in draft.state_dict().items():
   if '.lora_' in k:continue
   state[k.replace('.base_layer','')]=v.detach().cpu().contiguous()
  for name,mod in draft.named_modules():
   if isinstance(mod,LoraLayer):state[name+'.weight']=(mod.base_layer.weight.float()+mod.get_delta_weight('default').float()).to(torch.bfloat16).detach().cpu().contiguous()
 else:raise ValueError(kind)
 dst.mkdir(parents=True,exist_ok=True);save_file(state,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())

def train(a):
 torch.manual_seed(42);model,cfg=build(a.kind);model.train()
 parameters=[p for p in model.parameters() if p.requires_grad];n=sum(p.numel() for p in parameters)
 assert model.lm_head.weight.requires_grad is False
 opt=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=0,fused=True)
 count=32 if a.tag=='check' else 4096
 epochs=a.epochs;steps=math.ceil(math.ceil(count/2)/4)*epochs;step=0;history=[];t0=time.perf_counter();tprev=t0;opt.zero_grad(set_to_none=True)
 for epoch in range(epochs):
  accum=0;loss_sum=0;num=0
  for ids,h,mask in shard_batches(a.tag,epoch):
   torch.manual_seed(42000+epoch*10000+num)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,acc,metrics=model(ids,h,mask,collect_detailed_metrics=False)
   assert torch.isfinite(loss),float(loss)
   (loss/4).backward();accum+=1;num+=1;loss_sum+=float(loss.detach())
   if accum==4:
    g=torch.nn.utils.clip_grad_norm_(parameters,1.0);assert torch.isfinite(g)
    step+=1
    for pg in opt.param_groups:pg['lr']=1e-4*min(1,step/max(1,.05*steps))*.5*(1+math.cos(math.pi*max(0,(step-.05*steps)/(.95*steps))))
    opt.step();opt.zero_grad(set_to_none=True);accum=0
    if step%10==0 or step==1:print('TRAIN',a.kind,epoch,step,steps,'loss',float(loss),'elapsed',time.perf_counter()-t0,flush=True)
   if a.max_steps and step>=a.max_steps:break
  assert accum==0,'Unexpected partial accumulation; fixed dataset must be divisible by eight'
  history.append({'epoch':epoch+1,'mean_batch_loss':loss_sum/num,'microbatches':num,'seconds':time.perf_counter()-tprev});tprev=time.perf_counter()
  if a.max_steps and step>=a.max_steps:break
 torch.cuda.synchronize();training_seconds=time.perf_counter()-t0
 out=R/'modules'/a.tag/a.kind;out.mkdir(parents=True,exist_ok=True)
 torch.save({k:p.detach().cpu() for k,p in model.draft_model.named_parameters() if p.requires_grad},out/'final.pt')
 export(model,cfg,a.kind,R/'exports'/a.tag/a.kind)
 put(out/'summary.json',{'trainable_parameters':n,'optimizer_steps':step,'training_seconds':training_seconds,'history':history,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'lr':1e-4,'anchors_per_example':8,'batch_size':2,'gradient_accumulation':4,'checkpoint':'final'})
 print('TRAIN_DONE',a.kind,training_seconds,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=['mapper','lora'],required=True);p.add_argument('--tag',default='check');p.add_argument('--epochs',type=int,default=3);p.add_argument('--max-steps',type=int,default=0);train(p.parse_args())
