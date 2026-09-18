import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_reconstruction_20260913'))
from common import *
R=HERE/'eagle'
sys.path.insert(0,str(HERE))

from modules import EagleMSE as Reconstruction
import argparse,os,time,math,random,contextlib
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_file,save_file
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();d=a.domain
if not a.preflight:assert (R/f'validation/{d}_approved.json').exists(),'Audit must pass before full training'
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==2
torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(42)
draft=ROOT/'model_staging/eagle3_qwen3_4b';state=load_file(str(draft/'model.safetensors'));cfg=json.loads((draft/'config.json').read_text())
m=Reconstruction(state['fc.weight'],state['midlayer.hidden_norm.weight'],cfg['rms_norm_eps']).cuda();wrapped=DDP(m,device_ids=[rank]);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=0,fused=True)
rows=[]
for path in sorted((R/('validation' if a.preflight else 'paired')/d).glob('*.pt')):rows+=torch.load(path,weights_only=True,mmap=True)['rows']
if a.preflight:
 assert rows;rows=(rows*8)[:8];R=R/'validation_fits'
else:assert len(rows)==4096 and len({r['token_hash'] for r in rows})==4096
assert all(x['positions']==list(range(x['prompt_length']+x['response_length'])) for x in rows), 'Dense MSE must cover every token'
random.Random(42).shuffle(rows);history=[];torch.cuda.synchronize();t0=time.perf_counter()
for step in range(1 if a.preflight else 512):
 opt.zero_grad(set_to_none=True)
 for micro in range(2):
  batch=rows[step*8+micro*4+rank*2:step*8+micro*4+rank*2+2];count=max(len(x['positions']) for x in batch)
  x=torch.zeros(2,count,7680,device='cuda');y=torch.zeros_like(x);mask=torch.zeros(2,count,device='cuda')
  for i,r in enumerate(batch):
   n=len(r['positions']);x[i,:n]=r['adapted'].cuda().float();y[i,:n]=r['base'].cuda().float();mask[i,:n]=1
  # FP32 reconstruction: no vocabulary head or draft-body backpropagation.
  with wrapped.no_sync() if micro==0 else contextlib.nullcontext():
   loss=wrapped(x,y,mask);assert torch.isfinite(loss);(loss/2).backward()
 grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(grad)
 k=step+1;lr=1e-4*min(1,k/(.05*512))*.5*(1+math.cos(math.pi*max(0,(k-.05*512)/(.95*512))))
 for g in opt.param_groups:g['lr']=lr
 opt.step();value=loss.detach().clone();dist.all_reduce(value);value/=world
 if rank==0 and (k==1 or k%10==0 or k==512):
  torch.cuda.synchronize();row={'step':k,'total_steps':512,'loss':float(value),'elapsed_seconds':time.perf_counter()-t0};history.append(row);put(R/f'modules/{d}/progress.json',row);print('TRAIN',d,row,flush=True)
dist.barrier();torch.cuda.synchronize();seconds=time.perf_counter()-t0
if rank==0:
 out=R/f'exports/{d}';out.mkdir(parents=True,exist_ok=True)
 raw={'maps':m.maps.detach().cpu()};mod=R/f'modules/{d}';mod.mkdir(parents=True,exist_ok=True);torch.save(raw,mod/'final.pt');torch.save(opt.state_dict(),mod/'optimizer.pt')
 folded=m.folded().detach().cpu();state['fc.weight']=folded.to(torch.bfloat16).contiguous();save_file(state,str(out/'model.safetensors'))
 (out/'config.json').write_bytes((draft/'config.json').read_bytes())
 put(mod/'summary.json',{'domain':d,'objective':'normalized per-layer feature reconstruction + normalized post-RMSNorm context reconstruction','examples':len(rows),'preflight':a.preflight,'epochs':1,'sampling_fraction':1.,'segment':'prompt_response','updates':1 if a.preflight else 512,'batch_per_gpu':2,'gradient_accumulation':2,'world_size':world,'seed':42,'lr':1e-4,'weight_decay':0,'warmup_fraction':.05,'schedule':'cosine','clip_norm':1,'trainable_parameters':m.maps.numel(),'training_seconds':seconds,'training_gpu_hours':seconds*2/3600,'history':history,'checkpoint':'final','precision':'FP32 trainable maps and reconstruction operations; BF16 cached features and export','reduction':'mean positions within each example, then equal example mean','code_sha256':{p.name:sha(p) for p in R.glob('*.py')},'export_sha256':sha(out/'model.safetensors')})
dist.destroy_process_group()
