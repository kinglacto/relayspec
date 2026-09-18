"""Transformers paired prefill on saved LoRA-generated IDs. No new decoding."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_reconstruction_20260913'))
from common import *
R=HERE
sys.path.insert(0,str(HERE))

import argparse,time,sys,random
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
from dflash.model import extract_context_feature
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--gate',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
from objective import check
unit=check();d=a.domain
cfg=json.loads((ROOT/'experiments/dflash_ready_20260913/setup/qwen4b.json').read_text())
paths=sorted((ROOT/f'experiments/dflash_decay32_20260912/features/{d}').glob('*.pt'));assert len(paths)==128,len(paths)
layer_ids=json.loads((PAIR/'draft/config.json').read_text())['dflash_config']['target_layer_ids']
index=[];t0=time.perf_counter()
for path in paths:
 s=torch.load(path,weights_only=True,mmap=True)
 for j,row in enumerate(s['rows']):
  n=len(row['full_ids']);start=len(row['prompt_token_ids']);assert n-start>1 and row['full_ids'][:start]==row['prompt_token_ids']
  index.append((path,j,start,n,row.get('group_id'),hashlib.sha256(str(row['full_ids']).encode()).hexdigest()))
assert len(index)==4096 and len({x[5] for x in index})==4096
if a.gate:
 chosen={min(range(len(index)),key=lambda i:index[i][3]-index[i][2]),max(range(len(index)),key=lambda i:index[i][3]-index[i][2]),max(range(len(index)),key=lambda i:index[i][2]),0};index=[index[i] for i in sorted(chosen)]
else:
 assert (R/f'validation/{d}_approved.json').exists(),'Manual gate review required'
model=AutoModelForCausalLM.from_pretrained(PAIR/'target',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
model=PeftModel.from_pretrained(model,ROOT/cfg['adapters'][d],is_trainable=False).eval()
dst=R/('validation' if a.gate else 'paired')/d;dst.mkdir(parents=True,exist_ok=True)
records=[];audit=[];last=None;outshard=[];capture_seconds=0
with torch.inference_mode():
 for i,(path,j,start,n,gid,key) in enumerate(index):
  if not a.gate and (i//32)%a.workers!=a.worker:continue
  out=dst/f'{i//32:05d}.pt'
  if not a.gate and out.exists():continue
  if path!=last:s=torch.load(path,weights_only=True,mmap=True);last=path
  row=s['rows'][j];ids=torch.tensor([row['full_ids']],device='cuda');seed=int(hashlib.sha256(('42:'+key).encode()).hexdigest()[:16],16)
  from sampling import select_positions
  pos=select_positions(key,start,n,'prompt_response');positions=torch.tensor(pos,device='cuda')
  adapted=s['features'][j][pos].contiguous();assert adapted.shape==(len(pos),12800) and torch.isfinite(adapted).all()
  torch.cuda.synchronize();t=time.perf_counter()
  live=model.model.model(input_ids=ids,use_cache=False,output_hidden_states=True,return_dict=True)
  fresh=extract_context_feature(live.hidden_states,layer_ids)[0,positions].cpu().contiguous();del live
  # Cached vLLM features are provenance only. Both MSE sides are Transformers features.
  rel=float((fresh.float()-adapted.float()).norm()/adapted.float().norm().clamp_min(1e-9));adapted=fresh
  with model.disable_adapter():o=model.model.model(input_ids=ids,use_cache=False,output_hidden_states=True,return_dict=True)
  base=extract_context_feature(o.hidden_states,layer_ids)[0,positions].cpu().contiguous();del o
  torch.cuda.synchronize();dt=time.perf_counter()-t;capture_seconds+=dt;assert torch.isfinite(base).all() and torch.isfinite(adapted).all() and base.shape==adapted.shape
  record={'adapted':adapted,'base':base,'positions':pos,'token_hash':key,'group_id':gid,'source':str(path.relative_to(ROOT)),'source_row':j,'prompt_length':start,'response_length':n-start,'prefill_seconds':dt}
  outshard.append(record)
  if a.gate:audit.append({k:v for k,v in record.items() if k not in ['adapted','base']}|{'cached_adapted_relative_error':rel,'sample_token_ids':[row['full_ids'][p] for p in pos],'base_adapted_relative_difference':float((base.float()-adapted.float()).norm()/adapted.float().norm()),'prompt_excerpt_ids':row['full_ids'][:32]})
  if len(outshard)==32 or i==len(index)-1:
   torch.save({'rows':outshard,'layer_ids':layer_ids,'domain':d,'seed':42,'response_cap':4096,'source_token_ids_reused':True},out.with_suffix('.tmp'));out.with_suffix('.tmp').replace(out);outshard=[]
  if (i+1)%32==0:put(dst/f'progress_{a.worker}.json',{'completed':i+1,'total':len(index),'elapsed_seconds':time.perf_counter()-t0});print('CAPTURE',d,i+1,len(index),flush=True)
put(dst/('summary.json' if a.gate else f'worker_{a.worker}.json'),{'complete':True,'worker':a.worker,'workers':a.workers,'examples':len(index) if a.gate else sum((i//32)%a.workers==a.worker for i in range(len(index))),'sampling_fraction':1.,'segment':'prompt_response','generated_tokens':0,'prefill_seconds_this_attempt':capture_seconds,'wall_seconds_this_attempt':time.perf_counter()-t0,'base_model':str(PAIR/'target'),'adapter':cfg['adapters'][d],'layer_ids':layer_ids,'selection':'Every prompt and response token, including final response position','audit':audit,'unit_checks':unit,'source_code':{p.name:sha(p) for p in R.glob('*.py')}})
print('CAPTURE_DONE',d,'gate' if a.gate else 'full',flush=True)

if a.gate:
 # Actual-width loss/gradient/export checks on captured pairs, after releasing target memory.
 import gc
 del model;gc.collect();torch.cuda.empty_cache()
 from safetensors.torch import load_file
 from objective import Reconstruction
 state=load_file(str(PAIR/'draft/model.safetensors'));conf=json.loads((PAIR/'draft/config.json').read_text())
 m=Reconstruction(state['fc.weight'],state['hidden_norm.weight'],conf['rms_norm_eps']).cuda()
 data=torch.load(dst/'00000.pt',weights_only=True)['rows'];q=data[0];x=q['adapted'].cuda().float()[None];y=q['base'].cuda().float()[None];mask=torch.ones(x.shape[:2],device='cuda')
 zero=float(m(x,x,mask));assert zero<1e-9
 opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=0)
 losses=[]
 for _ in range(2):
  opt.zero_grad();loss=m(x,y,mask);assert torch.isfinite(loss);loss.backward();assert torch.isfinite(m.maps.grad).all();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
 import torch.nn.functional as F
 direct=F.linear(m.mapped(x),m.fc);folded=F.linear(x,m.folded());err=float((direct-folded).norm()/direct.norm());assert err<1e-5
 z=m.norm(direct);zbf=m.norm(F.linear(x,m.folded().bfloat16().float()));berr=float((z-zbf).norm()/z.norm());assert berr<.01
 put(dst/'fit_gate.json',{'zero_reference_loss':zero,'two_update_losses':losses,'gradient_finite':True,'fp32_fold_relative_error':err,'bf16_fold_relative_error':berr,'shape':[5,2560,2560],'generated_tokens':0,'backend':'Transformers both adapted and base'})
