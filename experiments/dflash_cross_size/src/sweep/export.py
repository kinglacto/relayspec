import os,fcntl
"""Immutable draft exports; fold only algebraically linear portions."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from specs import Variant
from train import make
from modules import context_export,ContextServing,rms,relative
from data import BASE,tensor,pairs
R=Path(os.environ.get("SD_SWEEP_OUTPUT",str(Path(__file__).resolve().parent)))
@torch.no_grad()
def export(v):
 out=R/'exports'/v.id
 if (out/'export.json').exists():return out
 assert not out.exists(),'Incomplete export must be quarantined, not silently overwritten'
 start=time.perf_counter();src=BASE/'model_staging/dflash_qwen3_4b/draft';weights=load_file(src/'model.safetensors');cfg=json.loads((src/'config.json').read_text());extras={};checks={}
 e4=tensor(BASE/'model_staging',4,'model.embed_tokens.weight')
 weights['embed_tokens.weight']=e4.clone();weights['lm_head.weight']=e4.clone()
 for s in v.modules():
  q=torch.load(R/'modules'/s.id/'final.pt',weights_only=True);assert q['spec']==s.__dict__;assert q['epoch']==2 and q['planned_epochs']==3 and q['selection']=='final_fixed_epoch'
  m=make(s).cuda();m.load_state_dict(q['model']);m.eval()
  if s.interface=='C':
   fc,a=context_export(m);weights['fc.weight']=fc.to(torch.bfloat16).cpu().contiguous()
   if a is not None:
    extras['context_adapter']=a.to(torch.bfloat16).cpu().contiguous();extras['context_fusion']=weights['fc.weight']
    weights['fc.weight']=torch.zeros(2560,20480,dtype=torch.bfloat16)
   cfg['target_hidden_size']=4096
   # Check actual held-out captured states after retaining the original N4.
   _,x,y,*_=next(pairs('train',1,v.length));x=x[:256].cuda()
   serving=ContextServing(s.fusion,s.order,fc.to(torch.bfloat16),None if a is None else a.to(torch.bfloat16)).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    predicted=m(x)[0];actual=m.frozen_norm(serving(x));err=relative(actual,predicted).mean().item()
   assert err<1e-3,err;checks['context_relative_mse']=err
  elif s.interface=='E':
   e8=tensor(BASE/'model_staging',8,'model.embed_tokens.weight').cuda();parts=[]
   for i in range(0,len(e8),2048):
    with torch.autocast('cuda',dtype=torch.bfloat16):parts.append(m(e8[i:i+2048]).to(torch.bfloat16).cpu())
   weights['embed_tokens.weight']=torch.cat(parts).contiguous()
  else:
   u8=tensor(BASE/'model_staging',8,'lm_head.weight').cuda()
   if s.order=='post':
    weights['lm_head.weight']=u8.cpu().contiguous();extras['head_adapter']=m.weight.to(torch.bfloat16).cpu().contiguous()
   else:
    weights['lm_head.weight']=(u8.float()@m.weight.float()).to(torch.bfloat16).cpu().contiguous()
   # Compare full logits on a bounded deterministic probe; checkpoint H states validated separately.
   g=torch.Generator(device='cuda').manual_seed(42);h=torch.randn(16,2560,device='cuda',dtype=torch.bfloat16,generator=g)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    expected=torch.nn.functional.linear(m(h),u8)
    actual=torch.nn.functional.linear(rms(h) if s.order=='pre' else m(h) if s.order=='post' else h,weights['lm_head.weight'].cuda())
   err=relative(actual,expected).mean().item();assert err<1e-3,err;checks['head_relative_mse']=err
  del m
 cfg['architectures']=['AblationDFlash'];cfg['tie_word_embeddings']=False;cfg['transfer_ablation']=v.json()
 out.mkdir(parents=True)
 # Hard-link immutable component shards: frozen D4 and reused E/H fits occupy disk once.
 shared=R/'shared_weights';shared.mkdir(exist_ok=True)
 ids={m.interface:m.id for m in v.modules()}
 parts=[('frozen_d4',{k:t for k,t in weights.items() if k not in ('fc.weight','embed_tokens.weight','lm_head.weight')}),
        ('fusion_'+ids.get('C','source'),{'fc.weight':weights['fc.weight']}),
        ('embedding_'+ids.get('E','source'),{'embed_tokens.weight':weights['embed_tokens.weight']}),
        ('head_'+ids.get('H','source'),{'lm_head.weight':weights['lm_head.weight']})]
 index={};total=0
 for tag,tensors in parts:
  path=shared/(tag+'.safetensors')
  with path.with_suffix('.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if not path.exists():
    tmp=path.with_suffix('.part');save_file({k:t.contiguous() for k,t in tensors.items()},tmp);tmp.replace(path)
  dest=out/path.name;os.link(path,dest)
  for k,t in tensors.items():index[k]=dest.name;total+=t.numel()*t.element_size()
 (out/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':index},indent=2))
 if extras:
  (out/'adapters').mkdir();save_file(extras,out/'adapters/weights.safetensors')
 (out/'config.json').write_text(json.dumps(cfg,indent=2))
 manifest={'variant':v.json(),'checks':checks,'wall_seconds':time.perf_counter()-start,'files':{p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in out.rglob('*') if p.is_file()}}
 (out/'export.json').write_text(json.dumps(manifest,indent=2));return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('variant');a=ap.parse_args();print(export(Variant.parse(json.loads(Path(a.variant).read_text()))))
