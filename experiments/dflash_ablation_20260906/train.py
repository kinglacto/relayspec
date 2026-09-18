"""Independent C/E/H optimization; fixed frozen tensors, recover at epoch boundaries."""
import argparse,json,time,math,os
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from specs import ModuleSpec
from modules import Context,Projection,relative,kl
from data import BASE,CACHE,pairs,batches,rows,tensor
from sampling import positions
R=Path(os.environ.get("SD_SWEEP_OUTPUT",str(Path(__file__).resolve().parent)))

def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)
from functools import lru_cache
@lru_cache(None)
def special_tokens():
 cfg=json.loads((BASE/'model_staging/dflash_qwen3_4b/draft/config.json').read_text())
 out={151643,151644,151645,cfg['dflash_config']['mask_token_id']}
 for k in ['mask_token_id','parallel_drafting_token_id']:
  if cfg.get(k) is not None:out.add(cfg[k])
 assert any(x not in (151643,151644,151645) for x in out),'Identify checkpoint mask token before E training'
 return sorted(out)
def embedding_items(split,size,length):
 for i,x in enumerate(rows(split,size)):
  p=positions(len(x['full_ids']),len(x['prompt_token_ids']),x['group_id']);p=[t for t in p if t<len(x['prompt_token_ids'])+length]
  ids=torch.tensor([x['full_ids'][t] for t in p]+special_tokens())
  yield i,ids,ids

def head_items(split,size,length):
 n=0
 for p in sorted((R/'head_features'/str(length)/split).glob('*.pt')):
  d=torch.load(p,weights_only=True)
  for h in d['features']:
   if n==size:return
   assert h.shape==(30,2560);yield n,h,h;n+=1
 assert n==size,(n,size)

def make(spec):
 if spec.interface=='C':
  d=load_file(BASE/'model_staging/dflash_qwen3_4b/draft/model.safetensors')
  return Context(d['fc.weight'],d['hidden_norm.weight'],spec)
 return Projection(4096 if spec.interface=='E' else 2560,2560 if spec.interface=='E' else 4096,spec.order)

def fit(spec,batch=2048,epochs=3,train_count=None,dev_count=256):
 train_count=spec.size if train_count is None else train_count
 assert torch.cuda.is_available();assert json.loads((CACHE/'manifest.json').read_text())['complete']
 torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 out=R/'modules'/spec.id;out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():return
 m=make(spec).cuda();opt=torch.optim.AdamW(m.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=0,fused=True)
 e4=e8=u8=None
 if spec.interface in ('E','H'):
  e4=tensor(BASE/'model_staging',4,'model.embed_tokens.weight').cuda()
  if spec.interface=='E':e8=tensor(BASE/'model_staging',8,'model.embed_tokens.weight').cuda()
  else:u8=tensor(BASE/'model_staging',8,'lm_head.weight').cuda();batch=128
 def items(split):
  size=train_count if split=='train' else dev_count
  return (pairs(split,size,spec.length) if spec.interface=='C' else embedding_items(split,size,spec.length) if spec.interface=='E' else head_items(split,size,spec.length))
 def losses(x,y):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if spec.interface=='C':return m.loss(x,y)
   if spec.interface=='E':return relative(m(e8[x]),e4[x])
   return kl(F.linear(m(x),u8),F.linear(x,e4))
 # Count positions using metadata/IDs, without rereading large feature tensors.
 if spec.interface=='H':total=train_count*30
 else:
  total=0
  for x in rows('train',train_count):
   p=positions(len(x['full_ids']),len(x['prompt_token_ids']),x['group_id'])
   total+=sum(t<len(x['prompt_token_ids'])+spec.length for t in p)+(len(special_tokens()) if spec.interface=='E' else 0)
 steps_epoch=math.ceil(total/batch);steps=steps_epoch*epochs;warm=max(1,int(.05*steps))
 start=0;step=0;best=float('inf');stale=0;history=[]
 resume=out/'resume.pt'
 if resume.exists():
  q=torch.load(resume,weights_only=False);assert q['spec']==spec.__dict__;m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);start=q['epoch']+1;step=q['step'];best=q['best'];stale=q['stale'];history=q['history']
 wall=time.perf_counter()
 for epoch in range(start,epochs):
  m.train();epoch_wall=time.perf_counter();train_sum=0
  for x,y,w in batches(items('train'),batch,42+epoch):
   rate=(step+1)/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm)))
   for g in opt.param_groups:g['lr']=1e-3*rate
   opt.zero_grad(set_to_none=True)
   # Fixed global scaling preserves equal total weight per example across batches.
   scale=(total/train_count)/batch
   micro=32 if spec.interface=='H' else batch
   for k in range(0,len(x),micro):
    xx=x[k:k+micro].pin_memory().cuda(non_blocking=True);yy=y[k:k+micro].pin_memory().cuda(non_blocking=True);ww=w[k:k+micro].cuda()
    l=losses(xx,yy);assert torch.isfinite(l).all();loss=(l*ww).sum()*scale;loss.backward();train_sum+=float((l.detach()*ww).sum())
   torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();step+=1
  m.eval();devsum=0
  with torch.no_grad():
   for x,y,w in batches(items('dev'),32 if spec.interface=='H' else batch,42):
    devsum+=float((losses(x.cuda(),y.cuda())*w.cuda()).sum())
  score=devsum/dev_count
  event={'epoch':epoch,'dev_loss':score,'train_loss':train_sum/train_count,'wall_seconds':time.perf_counter()-epoch_wall,'step':step};history.append(event);print(json.dumps(event),flush=True)
  if score<best:
   best=score;stale=0;atomic(out/'best.pt',{'spec':spec.__dict__,'model':m.state_dict(),'dev_loss':score,'epoch':epoch})
  else:stale+=1
  atomic(resume,{'spec':spec.__dict__,'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'step':step,'best':best,'stale':stale,'history':history})
  if stale>=2:break
 (out/'summary.json').write_text(json.dumps({'spec':spec.__dict__,'actual_train_examples':train_count,'actual_dev_examples':dev_count,'positions_per_epoch':total,'parameters':sum(x.numel() for x in m.parameters()),'best_dev_loss':best,'history':history,'wall_seconds_this_invocation':time.perf_counter()-wall,'job_id':os.environ.get('SLURM_JOB_ID'),'weighting':'equal example; special E tokens appended once/example'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('spec');p.add_argument('--probe',action='store_true');a=p.parse_args();fit(ModuleSpec(**json.loads(Path(a.spec).read_text())),batch=256 if a.probe else 2048,epochs=1 if a.probe else 3,train_count=8 if a.probe else None,dev_count=8 if a.probe else 256)
