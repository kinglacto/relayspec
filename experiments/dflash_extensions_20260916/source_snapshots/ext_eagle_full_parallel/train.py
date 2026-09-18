"""25% extension of the original MSE sweep using the audited Phase 2 optimizer and export loop."""
import argparse,contextlib,math,os,random,time,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file
from common import *
from data import Cache as OriginalCache
from assets import tensor
from modules import Mapper,Loss
from safetensors.torch import load_file
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'dflash_mse25_20260914'))
from sampling import select_positions
from cache_view import Cache as QuarterCache
R=HERE

def merge_body(draft):
 from peft.tuners.lora.layer import LoraLayer
 for name,module in list(draft.named_modules()):
  if isinstance(module,LoraLayer):
   module.merge(safe_merge=True);parent,_,leaf=name.rpartition('.');owner=draft.get_submodule(parent) if parent else draft;setattr(owner,leaf,module.get_base_layer())
def pilot_hashes():
 return {p.name:sha(p) for p in HERE.glob('*.py')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--kind',choices=['mlp','eagle'],required=True);p.add_argument('--cell',required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--loss',required=True);p.add_argument('--anchors',type=int,default=32);p.add_argument('--mse-cache');p.add_argument('--epochs',type=int,default=3);p.add_argument('--examples',type=int,default=4096);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--initialize-from');p.add_argument('--segment',required=True,choices=['response','prompt_response']);a=p.parse_args();c=config(a.config)
 require_same_tokens(c)
 if not a.preflight:assert read(HERE/'validation'/f'{a.kind}_approved.json')['passed']
 f={'id':a.cell,'kind':a.kind,'pair':'T1','loss':'mse','recipe':read(HERE/'config.json')};r=f['recipe']
 a.epochs=r['epochs'];a.examples=r['examples'];a.lr=r['lr']
 rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
 torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(42)
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
 n=8 if a.preflight else r['examples'];steps=(n*a.epochs)//8
 cache=QuarterCache(c,n) if a.kind=='mlp' else OriginalCache(c,n,root=HERE/'cache/eagle')
 original_load=cache.load
 def checked_load(index):
  row=original_load(index);assert row['fraction']==.25 and row['segment']==a.segment
  assert row['positions']==select_positions(row['token_hash'],row['prompt_length'],row['sequence_length'],a.segment)
  return row
 cache.load=checked_load
 setup_started=time.perf_counter()
 if a.kind=='mlp':
  fusion=tensor(path(c['source_draft']),'fc.weight').cuda();gain=tensor(path(c['source_draft']),'hidden_norm.weight').cuda()
  eps=read(path(c['source_draft'])/'config.json')['rms_norm_eps'];layers=5
 else:
  sd=load_file(str(ROOT/'model_staging/eagle3_qwen3_4b/model.safetensors'))
  fusion=sd['fc.weight'].cuda();gain=sd['midlayer.hidden_norm.weight'].cuda();eps=1e-6;layers=3
 interface=Mapper(fusion,read(path(c['target_model'])/'config.json')['hidden_size'],layers=layers,rank=r['mlp_bottleneck'],mlp=a.kind=='mlp')
 raw=Loss(interface,gain,eps).cuda();torch.cuda.synchronize();setup_seconds=time.perf_counter()-setup_started;initialization_seconds=0.;raw.train();model=DDP(raw,device_ids=[rank],broadcast_buffers=False)
 params=[p for p in raw.parameters() if p.requires_grad];assert params
 opt=torch.optim.AdamW(params,lr=r['lr'],weight_decay=0,fused=True)
 order=[]
 for epoch in range(a.epochs):
  part=list(range(n));random.Random(42+epoch).shuffle(part);order.extend(part)
 out=R/('validation_fits' if a.preflight else 'runs')/a.cell;out.mkdir(parents=True,exist_ok=True)
 ck=out/'resume.pt';start=0;elapsed=0.;history=[]
 if a.initialize_from and not ck.exists():
  parent=read(R/'runs'/a.initialize_from/'summary.json');assert parent['contract_sha256']==revision(c)
  state=torch.load(R/'runs'/a.initialize_from/'parameters.pt',weights_only=True,map_location='cpu');missing,unexpected=raw.load_state_dict(state,strict=False);assert not unexpected
 if ck.exists():
  old=torch.load(ck,weights_only=True,map_location='cpu');assert old['contract_sha256']==revision(c) and old['cell']==f and old['code_sha256']==pilot_hashes()
  raw.load_state_dict(old['parameters'],strict=False);opt.load_state_dict(old['optimizer']);start=old['step'];elapsed=old['elapsed'];history=old['history']
 torch.cuda.synchronize();t0=time.perf_counter()
 for step in range(start,steps):
  opt.zero_grad(set_to_none=True);micro_loss=0.
  for micro in range(2):
   idx=order[step*8+micro*4+rank*2:step*8+micro*4+rank*2+2]
   batch=cache.batch(idx,mse=True);torch.manual_seed(42000+rank*3000+step*2+micro)
   with model.no_sync() if micro==0 else contextlib.nullcontext():
    if f['loss']=='mse':loss=model(*batch)
    else:
     with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=model(*batch,collect_detailed_metrics=False)
    assert torch.isfinite(loss);(loss/2).backward();micro_loss+=float(loss.detach())/2
  norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm)
  k=step+1;scheduled_steps=(r['examples']*r['epochs'])//8;fraction=max(0,(k-.05*scheduled_steps)/(.95*scheduled_steps));lr=r['lr']*min(1,k/(.05*scheduled_steps))*.5*(1+math.cos(math.pi*fraction))
  for group in opt.param_groups:group['lr']=lr
  opt.step();v=torch.tensor(micro_loss,device='cuda');dist.all_reduce(v);v/=world
  if rank==0 and (k==1 or k%10==0 or k==steps):
   torch.cuda.synchronize();status={'step':k,'total_steps':steps,'loss':float(v),'lr':lr,'elapsed_seconds':elapsed+time.perf_counter()-t0};history.append(status);put(out/'progress.json',status)
  if k%128==0 or k==steps:
   if rank==0:
    tmp=ck.with_suffix('.tmp');torch.save({'parameters':{k:v.detach().cpu().clone() for k,v in raw.named_parameters() if v.requires_grad},'optimizer':opt.state_dict(),'step':k,'elapsed':elapsed+time.perf_counter()-t0,'history':history,'contract_sha256':revision(c),'code_sha256':pilot_hashes(),'cell':f},tmp);tmp.replace(ck)
   dist.barrier()
 dist.barrier();torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-t0
 if rank==0:
  export_started=time.perf_counter();count=sum(p.numel() for p in params)
  state={k:v.detach().cpu().clone() for k,v in raw.named_parameters() if v.requires_grad};torch.save(state,out/'parameters.pt')
  export=out/'export';export.mkdir(exist_ok=True)
  weights={'fc.weight':interface.folded().detach().cpu().to(torch.bfloat16).contiguous()}
  save_file(weights,str(export/'overrides.safetensors'))
  torch.save({k:v.detach().cpu().clone() for k,v in interface.state_dict().items()},export/'mapper.pt')
  put(export/'export.json',{'cell':a.cell,'pair':'T1','base_draft':c['source_draft'],'embedding_head_model':c['source_model'],'layers':c['target_layers'],'kind':a.kind,'contract_sha256':revision(c)})
  put(out/'summary.json',{'complete':True,'cell':f,'examples':n,'updates':steps,'trainable_parameters':count,'training_seconds':seconds,'model_setup_seconds':setup_seconds,'interface_initialization_seconds':initialization_seconds,'export_seconds':time.perf_counter()-export_started,'training_gpu_hours':2*seconds/3600,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'contract_sha256':revision(c),'code_sha256':pilot_hashes(),'history':history,'preflight_only':a.preflight,'initialized_from':a.initialize_from,'additional_epochs':a.epochs,'optimizer_restarted':bool(a.initialize_from),'rerun_source_sha256':digest(Path(__file__).read_text()),'sampling_manifest':read(HERE/'config.json')})
 dist.destroy_process_group()
if __name__=='__main__':main()
