"""Dense causal NTP with exact full-train coverage and global-token normalization."""
from common import *
from model import Direct,ARCHES,LOSSES
import torch,torch.distributed as dist
import argparse,os,math,time,random
from collections import OrderedDict

def load_catalog():
 out=[]
 for p in sorted((R/'teacher/full').glob('*.pt')):
  x=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
  for i,row in enumerate(x['rows']):out.append({'shard':p.name,'index':i,'group_id':row['group_id'],'length':len(row['full_ids']),'labels':len(row['output_ids'])})
 return out

def schedule(catalog,epoch):
 groups={}
 for x in catalog:groups.setdefault(x['shard'],[]).append(x)
 rng=random.Random(42+epoch);keys=list(groups);rng.shuffle(keys);ordered=[]
 for key in keys:
  rows=groups[key][:];rng.shuffle(rows);rows.sort(key=lambda x:x['length']//64);ordered.extend(rows)
 return [ordered[i:i+8] for i in range(0,len(ordered),8)]

class Cache:
 def __init__(self):self.data=OrderedDict()
 def row(self,spec):
  key=spec['shard']
  if key not in self.data:
   self.data[key]=(torch.load(R/'features/full'/key,weights_only=True,mmap=True,map_location='cpu'),torch.load(R/'teacher/full'/key,weights_only=True,mmap=True,map_location='cpu'))
   if len(self.data)>2:self.data.popitem(last=False)
  self.data.move_to_end(key);f,t=self.data[key];i=spec['index'];row=t['rows'][i]
  assert row['group_id']==spec['group_id'] and row['full_ids']==f['rows'][i]['full_ids']
  return torch.tensor(row['full_ids'],device='cuda')[None],f['features'][i].cuda()[None],t['last_hidden'][i].cuda()[None],len(row['prompt_token_ids'])

def main(a):
 world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('LOCAL_RANK','0'));torch.cuda.set_device(rank)
 if world>1:dist.init_process_group('nccl')
 torch.manual_seed(42);model=Direct(a.arch).cuda().train();params=[p for p in model.parameters() if p.requires_grad]
 catalog=load_catalog()
 if a.limit_examples:catalog=catalog[:a.limit_examples]
 else:assert len(catalog)==18019
 steps=math.ceil(len(catalog)/8)*a.epochs;tag=a.tag or f'{a.arch}_{a.objective}';out=R/'modules'/tag;out.mkdir(parents=True,exist_ok=True)
 opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0,fused=True)
 cache=Cache();step=0;history=[];labels_seen=0;t0=time.perf_counter();start_epoch=0;skip=0
 if (out/'resume.pt').exists():
  saved=torch.load(out/'resume.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['parameters'],strict=False);opt.load_state_dict(saved['optimizer']);step=saved['step'];history=saved['history'];labels_seen=saved['labels_seen'];t0-=saved['seconds'];start_epoch=saved['epoch'];skip=saved['next_batch']
 for epoch in range(start_epoch,a.epochs):
  batches=schedule(catalog,epoch)
  for bi,batch in enumerate(batches):
   if epoch==start_epoch and bi<skip:continue
   denominator=sum(x['labels'] for x in batch);opt.zero_grad(set_to_none=True);totals=torch.zeros(3,device='cuda',dtype=torch.float64)
   for item in batch[rank::world]:
    ids,h,teacher,prompt=cache.row(item)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,metrics=model.loss(ids,h,teacher,prompt,a.objective)
    assert metrics['labels']==item['labels'] and torch.isfinite(loss)
    (loss*(item['labels']/denominator)).backward()
    totals+=torch.tensor([float(loss.detach())*item['labels'],metrics['ce']*item['labels'],metrics['mse']*item['labels']],device='cuda',dtype=torch.float64)
    del ids,h,teacher,loss
   for p in params:
    if p.grad is None:p.grad=torch.zeros_like(p)
    if world>1:dist.all_reduce(p.grad)
   if world>1:dist.all_reduce(totals)
   if a.audit_gradients and step==0 and rank==0:
    torch.save({'parameters':{k:p.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad},'gradients':{k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad},'global_labels':denominator},out/'first_gradient.pt')
   grad=torch.nn.utils.clip_grad_norm_(params,1);assert torch.isfinite(grad)
   step+=1;lr=1e-4*min(1,step/max(1,.05*steps))*.5*(1+math.cos(math.pi*max(0,(step-.05*steps)/(.95*steps))))
   for group in opt.param_groups:group['lr']=lr
   opt.step();labels_seen+=denominator
   record={'step':step,'epoch':epoch+1,'loss':float(totals[0]/denominator),'ce':float(totals[1]/denominator),'mse':float(totals[2]/denominator),'labels_seen':labels_seen,'seconds':time.perf_counter()-t0}
   if rank==0 and (step%10==0 or step==1):put(out/'progress.json',{**record,'total_steps':steps});print('TRAIN',a.arch,a.objective,json.dumps(record),flush=True)
   if step%100==0 or bi+1==len(batches):
    if rank==0:
     history.append(record);saved={'parameters':{k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},'optimizer':opt.state_dict(),'step':step,'epoch':epoch,'next_batch':bi+1,'seconds':time.perf_counter()-t0,'history':history,'labels_seen':labels_seen};torch.save(saved,out/'resume.tmp');(out/'resume.tmp').replace(out/'resume.pt')
    if world>1:dist.barrier()
   if a.max_steps and step>=a.max_steps:break
  if a.max_steps and step>=a.max_steps:break
 if not a.max_steps:assert labels_seen==sum(x['labels'] for x in catalog)*a.epochs
 if world>1:dist.barrier()
 if rank==0:
  torch.save({k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},out/'final.pt');model.export(R/'exports'/tag)
  put(out/'summary.json',{'arch':a.arch,'objective':a.objective,'count':len(catalog),'steps':step,'epochs':a.epochs,'labels_seen':labels_seen,'seconds':time.perf_counter()-t0,'gpu_hours':world*(time.perf_counter()-t0)/3600,'world_size':world,'history':history,'trainable_parameters':sum(p.numel() for p in params),'normalization':'global token mean per update, including final partial batch','checkpoint':'final','coverage':'all response tokens once per epoch, first response predicted from last prompt token','initial':'frozen exported initial NanoCoder fusion as common base; new residuals start at zero','source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
 if world>1:dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arch',choices=ARCHES,required=True);p.add_argument('--objective',choices=LOSSES,required=True);p.add_argument('--audit-gradients',action='store_true');p.add_argument('--tag');p.add_argument('--epochs',type=int,default=3);p.add_argument('--limit-examples',type=int,default=0);p.add_argument('--max-steps',type=int,default=0);main(p.parse_args())
