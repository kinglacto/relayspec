"""Dense token coverage using unchanged upstream blocks/CE, bounded anchor chunks."""
import os,contextlib
from dense import install, chunks
from objectives import configure
from model import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def batches(tag,epoch,rank,world,count):
 paths=sorted((PREV/'features'/tag).glob('*.pt'))[:count//32];rng=random.Random(42+epoch);rng.shuffle(paths)
 for pi,path in enumerate(paths):
  s=torch.load(path,weights_only=True,mmap=True)
  indices=list(range(len(s['rows'])));rng.shuffle(indices);indices.sort(key=lambda i:len(s['rows'][i]['full_ids'])//64)
  for start in range(0,len(indices),2):
   # Every rank participates even for the one-shard bounded check.
   if (pi*16+start//2)%world!=rank:continue
   ii=indices[start:start+2];data=[s['rows'][i] for i in ii];S=max(len(x['full_ids']) for x in data)
   ids=torch.zeros((len(ii),S),dtype=torch.long);h=torch.zeros((len(ii),S,12800),dtype=torch.bfloat16);mask=torch.zeros((len(ii),S))
   for j,(i,x) in enumerate(zip(ii,data)):
    n=len(x['full_ids']);ids[j,:n]=torch.tensor(x['full_ids']);h[j,:n]=s['features'][i];mask[j,len(x['prompt_token_ids']):n]=1
   yield ids.cuda(),h.cuda(),mask.cuda()

def main(a):
 rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
 torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(a.seed)
 raw,cfg=build(a.kind)
 initial=R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt'
 state=torch.load(initial,weights_only=True,map_location='cpu');raw.draft_model.load_state_dict(state,strict=False)
 assert set(state)=={k for k,p in raw.draft_model.named_parameters() if p.requires_grad}
 install(raw)
 configure(raw,a.objective)
 raw.train();model=raw
 parameters=[p for p in raw.parameters() if p.requires_grad]
 n=sum(p.numel() for p in parameters);opt=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=0,fused=True)
 count=a.count;total_steps=count//8*a.epochs;step=0;history=[];supervised=0;t0=time.perf_counter();opt.zero_grad(set_to_none=True)
 resume_path=R/'modules'/(a.output_tag or a.tag)/a.kind/'resume.pt'
 resume=None
 if resume_path.exists():
  resume=torch.load(resume_path,weights_only=False,map_location='cpu')
  raw.draft_model.load_state_dict(resume['parameters'],strict=False);opt.load_state_dict(resume['optimizer'])
  step=resume['step'];history=resume['history'];t0-=resume['elapsed_seconds'];supervised=resume['supervised_by_rank'][rank]
 for epoch in range(a.epochs):
  if resume and epoch<resume['epoch']:continue
  starttime=time.perf_counter();accum=0;loss_sum=0;num=0
  for batch_index,(ids,h,mask) in enumerate(batches(a.tag,epoch,rank,world,count)):
   if resume and epoch==resume['epoch'] and batch_index<resume['next_batch']:
    num+=1
    loss_sum=resume['loss_sums'][rank]
    continue
   torch.manual_seed(a.seed*1000+epoch*10000+rank*3000+num)
   plan,total_labels=chunks(mask)
   # Accumulate unnormalized objective gradients, then normalize the entire
   # microbatch before averaging microbatches/ranks. AUF support is detached.
   previous=[p.grad.detach().clone() if p.grad is not None else None for p in parameters]
   opt.zero_grad(set_to_none=True)
   numerator=0.;denominator=0.
   for anchors,keep,den,end in plan:
    raw.dense_anchors=anchors;raw.dense_keep=keep
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,acc,metrics=model(ids[:,:end],h[:,:end],mask[:,:end],collect_detailed_metrics=False)
    num_chunk,den_chunk=metrics['loss_terms'];weight=float(den_chunk)
    assert torch.isfinite(loss) and weight>0
    (loss*(weight/total_labels)).backward()
    numerator+=float(num_chunk);denominator+=weight
   for p,old in zip(parameters,previous):
    assert p.grad is not None
    p.grad.mul_(total_labels/denominator/2)
    if old is not None:p.grad.add_(old)
   batch_loss=numerator/denominator
   supervised+=total_labels
   num+=1;accum+=1;loss_sum+=batch_loss
   if accum==2:
    for p in parameters:
     dist.all_reduce(p.grad);p.grad.div_(world)
    grad=torch.nn.utils.clip_grad_norm_(parameters,1);assert torch.isfinite(grad)
    step+=1
    lr=1e-4*min(1,step/max(1,.05*total_steps))*.5*(1+math.cos(math.pi*max(0,(step-.05*total_steps)/(.95*total_steps))))
    for g in opt.param_groups:g['lr']=lr
    opt.step();opt.zero_grad(set_to_none=True);accum=0
    if step%100==0:
     loss_totals=[None]*world;dist.all_gather_object(loss_totals,loss_sum)
     supervised_totals=[None]*world;dist.all_gather_object(supervised_totals,supervised)
     if rank==0:
      resume_path.parent.mkdir(parents=True,exist_ok=True)
      state={'supervised_by_rank':supervised_totals,'parameters':{k:p.detach().cpu() for k,p in raw.draft_model.named_parameters() if p.requires_grad},'optimizer':opt.state_dict(),'step':step,'epoch':epoch,'next_batch':batch_index+1,'loss_sums':loss_totals,'history':history,'elapsed_seconds':time.perf_counter()-t0,'anchor_rng':'manual seed derived from seed/epoch/rank/microbatch index before each forward'}
      torch.save(state,resume_path.with_suffix('.tmp'));resume_path.with_suffix('.tmp').replace(resume_path)
     dist.barrier()
    if rank==0 and (step%10==0 or step==1):
     status={'epoch':epoch+1,'step':step,'total_steps':total_steps,'loss_local':batch_loss,'supervised_tokens_rank':supervised,'elapsed_seconds':time.perf_counter()-t0}
     put(R/'modules'/(a.output_tag or a.tag)/a.kind/'progress.json',status);print('TRAIN',a.kind,json.dumps(status),flush=True)
   if a.max_steps and step>=a.max_steps:break
  assert accum==0
  sums=torch.tensor([loss_sum,num],device='cuda');dist.all_reduce(sums)
  history.append({'epoch':epoch+1,'mean_batch_loss':float(sums[0]/sums[1]),'microbatches':int(sums[1]),'seconds':time.perf_counter()-starttime})
  if a.max_steps and step>=a.max_steps:break
 count_tensor=torch.tensor(supervised,device='cuda',dtype=torch.long);dist.all_reduce(count_tensor)
 if a.count==18016 and not a.max_steps:assert int(count_tensor)==5242556*a.epochs
 dist.barrier();seconds=time.perf_counter()-t0
 if rank==0:
  out=R/'modules'/(a.output_tag or a.tag)/a.kind;out.mkdir(parents=True,exist_ok=True)
  torch.save({k:p.detach().cpu() for k,p in raw.draft_model.named_parameters() if p.requires_grad},out/'final.pt')
  export(raw,cfg,a.kind,R/'exports'/(a.output_tag or a.tag)/a.kind)
  put(out/'summary.json',{'objective':a.objective,'normalization':'weighted mean within each microbatch, equal microbatch and rank average','trainable_parameters':n,'optimizer_steps':step,'training_seconds':seconds,'training_gpu_hours':seconds*world/3600,'world_size':world,'seed':a.seed,'variant':a.kind,'history':history,'peak_cuda_bytes_rank0':torch.cuda.max_memory_allocated(),'lr':1e-4,'anchors_per_example':'dense tiling stride15','supervised_tokens_rank0':supervised,'supervised_tokens_global':int(count_tensor),'coverage':'Every response token after the initial clean anchor exactly once per epoch','batch_per_gpu':2,'gradient_accumulation':2,'checkpoint':'final','initial_checkpoint_sha256':sha(initial),'count':count,'continued_training':True,'optimizer_reset':True,'source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
  print('TRAIN_DONE',a.kind,seconds,flush=True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--objective',required=True,choices=['decay7','auf']);p.add_argument('--count',type=int,default=18016);p.add_argument('--kind',required=True,choices=VARIANTS);p.add_argument('--tag',default='full');p.add_argument('--output-tag',default=None);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3);p.add_argument('--max-steps',type=int,default=0);main(p.parse_args())
