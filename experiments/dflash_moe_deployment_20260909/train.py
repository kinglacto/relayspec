"""Two GPUs per variant; identical global example/anchor budgets and final checkpoints."""
import os,contextlib
from model import *
from mixture import InterfaceMixture
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def batches(bank,epoch,rank,world):
 D=domains(bank);allpaths=[]
 for d in range(len(D)):
  paths=sorted((R.parent/FAMILIES[d]/'features/full').glob('*.pt'));assert len(paths)==128,(D[d],len(paths))
  random.Random(42+epoch).shuffle(paths);allpaths.append(paths)
 # Interleaved domain shards; both ranks cover half of every domain. No resampling.
 counter=0
 for pi in range(128):
  for d,paths in enumerate(allpaths):
   s=torch.load(paths[pi],weights_only=True,mmap=True)
   indices=list(range(len(s['rows'])));assert len(indices)==32
   random.Random(42+epoch+pi).shuffle(indices);indices.sort(key=lambda i:len(s['rows'][i]['full_ids'])//64)
   for start in range(0,32,2):
    assigned=counter%world;counter+=1
    if assigned!=rank:continue
    ii=indices[start:start+2];data=[s['rows'][i] for i in ii];S=max(len(x['full_ids']) for x in data)
    ids=torch.zeros((2,S),dtype=torch.long);h=torch.zeros((2,S,12800),dtype=torch.bfloat16);mask=torch.zeros((2,S))
    for j,(i,x) in enumerate(zip(ii,data)):
     n=len(x['full_ids']);ids[j,:n]=torch.tensor(x['full_ids']);h[j,:n]=s['features'][i];mask[j,len(x['prompt_token_ids']):n]=1
    yield d,ids.cuda(),h.cuda(),mask.cuda()

def main(a):
 rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
 torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(a.seed)
 raw,cfg=build('fusion_r56')
 bank=torch.load(R/'setup'/f'{a.bank}_bank.pt',weights_only=True,map_location='cuda')
 raw.draft_model.fc=InterfaceMixture(raw.draft_model.fc.weight,bank,a.kind=='scratch').cuda()
 raw.train();model=DDP(raw,device_ids=[rank],broadcast_buffers=False)
 parameters=[p for p in raw.parameters() if p.requires_grad]
 n=sum(p.numel() for p in parameters);opt=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=0,fused=True)
 count=4096*len(domains(a.bank));total_steps=count//8*a.epochs;step=0;history=[];t0=time.perf_counter();opt.zero_grad(set_to_none=True)
 resume_path=R/'modules'/(a.output_tag or a.tag)/a.kind/'resume.pt'
 resume=None
 if resume_path.exists():
  resume=torch.load(resume_path,weights_only=False,map_location='cpu')
  raw.draft_model.load_state_dict(resume['parameters'],strict=False);opt.load_state_dict(resume['optimizer'])
  step=resume['step'];history=resume['history'];t0-=resume['elapsed_seconds']
 for epoch in range(a.epochs):
  if resume and epoch<resume['epoch']:continue
  starttime=time.perf_counter();accum=0;loss_sum=0;num=0
  for batch_index,(domain,ids,h,mask) in enumerate(batches(a.bank,epoch,rank,world)):
   raw.draft_model.fc.select(domain)
   if resume and epoch==resume['epoch'] and batch_index<resume['next_batch']:
    num+=1
    loss_sum=resume['loss_sums'][rank]
    continue
   torch.manual_seed(a.seed*1000+epoch*10000+rank*3000+num)
   with model.no_sync() if accum==0 else contextlib.nullcontext():
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,acc,metrics=model(ids,h,mask,collect_detailed_metrics=False)
    assert torch.isfinite(loss);(loss/2).backward()
   num+=1;accum+=1;loss_sum+=float(loss.detach())
   if accum==2:
    grad=torch.nn.utils.clip_grad_norm_(parameters,1);assert torch.isfinite(grad)
    step+=1
    lr=1e-4*min(1,step/max(1,.05*total_steps))*.5*(1+math.cos(math.pi*max(0,(step-.05*total_steps)/(.95*total_steps))))
    for g in opt.param_groups:g['lr']=lr
    opt.step();opt.zero_grad(set_to_none=True);accum=0
    if step%100==0:
     loss_totals=[None]*world;dist.all_gather_object(loss_totals,loss_sum)
     if rank==0:
      resume_path.parent.mkdir(parents=True,exist_ok=True)
      state={'parameters':{k:p.detach().cpu() for k,p in raw.draft_model.named_parameters() if p.requires_grad},'optimizer':opt.state_dict(),'step':step,'epoch':epoch,'next_batch':batch_index+1,'loss_sums':loss_totals,'history':history,'elapsed_seconds':time.perf_counter()-t0,'anchor_rng':'manual seed derived from seed/epoch/rank/microbatch index before each forward'}
      torch.save(state,resume_path.with_suffix('.tmp'));resume_path.with_suffix('.tmp').replace(resume_path)
     dist.barrier()
    if rank==0 and (step%10==0 or step==1):
     status={'epoch':epoch+1,'step':step,'total_steps':total_steps,'loss_local':float(loss),'elapsed_seconds':time.perf_counter()-t0}
     put(R/'modules'/(a.output_tag or a.tag)/a.kind/'progress.json',status);print('TRAIN',a.kind,json.dumps(status),flush=True)
   if a.max_steps and step>=a.max_steps:break
  assert accum==0
  sums=torch.tensor([loss_sum,num],device='cuda');dist.all_reduce(sums)
  history.append({'epoch':epoch+1,'mean_batch_loss':float(sums[0]/sums[1]),'microbatches':int(sums[1]),'seconds':time.perf_counter()-starttime})
  if a.max_steps and step>=a.max_steps:break
 dist.barrier();seconds=time.perf_counter()-t0
 if rank==0:
  out=R/'modules'/(a.output_tag or a.tag)/a.kind;out.mkdir(parents=True,exist_ok=True)
  torch.save({k:p.detach().cpu() for k,p in raw.draft_model.named_parameters() if p.requires_grad},out/'final.pt')
  dst=R/'exports'/(a.output_tag or a.tag)/a.kind;dst.mkdir(parents=True,exist_ok=True)
  torch.save({k:v.detach().cpu() for k,v in raw.draft_model.fc.state_dict().items() if k!='base'},dst/'mixture.pt')
  put(out/'summary.json',{'trainable_parameters':n,'optimizer_steps':step,'training_seconds':seconds,'training_gpu_hours':seconds*world/3600,'world_size':world,'seed':a.seed,'variant':a.kind,'domains':domains(a.bank),'examples_per_domain':4096,'epochs':a.epochs,'expert_initialization':'Kaiming A and zero B' if a.kind=='scratch' else 'frozen fitted r56 experts','router_initialization':'zero feature weights, diagonal target-ID bias +2/off-diagonal -2; fresh in both variants','history':history,'peak_cuda_bytes_rank0':torch.cuda.max_memory_allocated(),'lr':1e-4,'anchors_per_example':8,'batch_per_gpu':2,'gradient_accumulation':2,'checkpoint':'final','source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
  if not a.max_steps:
   from router_analysis import analyze
   analyze(raw.draft_model.fc,a.bank,out)
  print('TRAIN_DONE',a.kind,seconds,flush=True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',required=True,choices=['router','scratch']);p.add_argument('--bank',required=True,choices=['pair','triple']);p.add_argument('--tag',default='full');p.add_argument('--output-tag',default=None);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3);p.add_argument('--max-steps',type=int,default=0);main(p.parse_args())
