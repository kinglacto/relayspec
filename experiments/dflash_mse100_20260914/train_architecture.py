"""T1 architecture fits using the existing pinned training/export loop. No job submission."""
import argparse,contextlib,math,os,random,time,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file
from common import *
from data import Cache
from assets import load_training

def merge_body(draft):
 from peft.tuners.lora.layer import LoraLayer
 for name,module in list(draft.named_modules()):
  if isinstance(module,LoraLayer):
   module.merge(safe_merge=True);parent,_,leaf=name.rpartition('.');owner=draft.get_submodule(parent) if parent else draft;setattr(owner,leaf,module.get_base_layer())
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--cell',required=True);p.add_argument('--kind',required=True,choices=['fusion','ba28','ba56','ba128','joint','body128']);p.add_argument('--preflight',action='store_true');p.add_argument('--loss',required=True);p.add_argument('--anchors',type=int,default=32);p.add_argument('--mse-cache');p.add_argument('--epochs',type=int,default=3);p.add_argument('--examples',type=int,default=4096);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--initialize-from');a=p.parse_args();c=config(a.config)
 require_same_tokens(c)
 assert c['pair']=='T1' and a.loss in ['auf','decay7']
 assert a.anchors==32 and a.epochs==3 and a.initialize_from is None and a.mse_cache is None
 if not a.preflight:
  release(c,'train')
  selected=read(HERE/'selected_recipe.json')
  assert a.examples==selected['examples'] and a.epochs==selected['epochs'] and a.lr==selected['learning_rates'][a.loss]
  approved=read(HERE/'validation'/f'{a.cell}_architecture_approved.json')
  assert approved['approved'] and approved['cell']==a.cell and approved['trainer_sha256']==sha(Path(__file__))
  assert approved['kind']==a.kind and approved['loss']==a.loss
  assert approved['examples']==a.examples and approved['epochs']==a.epochs and approved['anchors']==a.anchors
 f=next(x for x in read(R/'setup/manifest.json')['fits'] if x['id']=='T1_'+a.kind+'_'+a.loss+'_n4096_a32');f=dict(f);f['recipe']=dict(f['recipe']);f['id']=a.cell;f['recipe'].update(epochs=a.epochs,examples=a.examples,lr=a.lr,anchors=a.anchors);r=f['recipe'];assert f['pair']==c['pair']
 rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
 torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(42)
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
 n=8 if a.preflight else r['examples'];steps=(n*a.epochs)//8
 cache=Cache(c,r['examples'] if a.preflight else n,root=Path(a.mse_cache) if a.mse_cache else None)
 preflight_cases=[]
 if a.preflight:
  cohort_rows=cache.rows
  chosen=[]
  for key in [lambda x:x['length'],lambda x:x['response_length'],lambda x:x['length']-x['response_length']]:
   for pick in [min,max]:
    idx=pick(range(len(cohort_rows)),key=lambda i:key(cohort_rows[i]))
    if idx not in chosen:chosen.append(idx)
  for idx in range(len(cohort_rows)):
   if len(chosen)==8:break
   if idx not in chosen:chosen.append(idx)
  cache.rows=[cohort_rows[i] for i in chosen]
  preflight_cases=[{'id':x['id'],'length':x['length'],'response_length':x['response_length']} for x in cache.rows]
 if a.loss=='mse':
  original_load=cache.load
  def selected_load(index):
   old=original_load(index);row=dict(old);order=old.get('selection_order')
   if order is None:
    order=list(range(len(old['positions'])));random.Random(int(digest({'id':old['id'],'sweep':42})[:16],16)).shuffle(order)
   ix=order[:a.anchors];row['positions']=[old['positions'][j] for j in ix];row['paired_target']=old['paired_target'][ix];row['paired_source']=old['paired_source'][ix];return row
  cache.load=selected_load
 setup_started=time.perf_counter();raw,draft,cfg=load_training(c,f['kind'],f['loss'],r['anchors']);torch.cuda.synchronize();setup_seconds=time.perf_counter()-setup_started;initialization_seconds=getattr(draft.fc,'initialization_seconds',0.);raw.train();model=DDP(raw,device_ids=[rank],broadcast_buffers=False)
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
  old=torch.load(ck,weights_only=True,map_location='cpu');assert old['contract_sha256']==revision(c) and old['cell']==f and old['code_sha256']==code_hashes() and old['trainer_sha256']==sha(Path(__file__))
  raw.load_state_dict(old['parameters'],strict=False);opt.load_state_dict(old['optimizer']);start=old['step'];elapsed=old['elapsed'];history=old['history']
 torch.cuda.synchronize();t0=time.perf_counter()
 for step in range(start,steps):
  opt.zero_grad(set_to_none=True);micro_loss=0.
  for micro in range(2):
   idx=order[step*8+micro*4+rank*2:step*8+micro*4+rank*2+2]
   batch=cache.batch(idx,native=f['kind']=='body128',mse=f['loss']=='mse');torch.manual_seed(42000+rank*3000+step*2+micro)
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
    tmp=ck.with_suffix('.tmp');torch.save({'parameters':{k:v.detach().cpu().clone() for k,v in raw.named_parameters() if v.requires_grad},'optimizer':opt.state_dict(),'step':k,'elapsed':elapsed+time.perf_counter()-t0,'history':history,'contract_sha256':revision(c),'code_sha256':code_hashes(),'cell':f,'trainer_sha256':sha(Path(__file__))},tmp);tmp.replace(ck)
   dist.barrier()
 dist.barrier();torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-t0
 if rank==0:
  export_started=time.perf_counter();count=sum(p.numel() for p in params);fold_error=None
  if f['kind']!='body128':
   with torch.no_grad():
    probe=torch.randn(2,3,draft.fc.dt*5,device='cuda');direct=draft.fc(probe);folded=torch.nn.functional.linear(probe,draft.fc.folded());fold_error=float((direct-folded).norm()/direct.norm().clamp_min(1e-12));assert fold_error<1e-5
  state={k:v.detach().cpu().clone() for k,v in raw.named_parameters() if v.requires_grad};torch.save(state,out/'parameters.pt')
  export=out/'export';export.mkdir(exist_ok=True)
  if f['kind']=='body128':
   merge_body(draft);weights={k:v.detach().cpu().to(torch.bfloat16).contiguous() for k,v in draft.state_dict().items() if any('.'+name+'.weight' in k for name in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])};assert 'fc.weight' not in weights
  else:
   weights={'fc.weight':draft.fc.folded().detach().cpu().to(torch.bfloat16).contiguous()}
   torch.save({'initial':draft.fc.initial.cpu(),'fusion':draft.fc.fusion.cpu(),'maps':draft.fc.maps().detach().cpu() if f['kind']=='fivew' or f['kind'].startswith('ba') else None},out/'interface.pt')
  save_file(weights,str(export/'overrides.safetensors'))
  put(export/'export.json',{'cell':a.cell,'pair':c['pair'],'base_draft':c['native_draft'] if f['kind']=='body128' else c['source_draft'],'embedding_head_model':c['target_model'] if f['kind']=='body128' else c['source_model'],'layers':c['native_layers'] if f['kind']=='body128' else c['target_layers'],'kind':f['kind'],'contract_sha256':revision(c)})
  put(out/'summary.json',{'complete':True,'cell':f,'examples':n,'updates':steps,'trainable_parameters':count,'training_seconds':seconds,'model_setup_seconds':setup_seconds,'interface_initialization_seconds':initialization_seconds,'export_seconds':time.perf_counter()-export_started,'training_gpu_hours':2*seconds/3600,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'contract_sha256':revision(c),'code_sha256':code_hashes(),'history':history,'preflight_only':a.preflight,'initialized_from':a.initialize_from,'additional_epochs':a.epochs,'optimizer_restarted':bool(a.initialize_from),'trainer_sha256':sha(Path(__file__)),'preflight_cases':preflight_cases,'fp32_fold_relative_error':fold_error,'source_wrapper_sha256':'5458c217adff32bc6ed99a6bdc9fe0d94d9f23319253879d0691844bb50819a8'})
 dist.destroy_process_group()
if __name__=='__main__':main()
