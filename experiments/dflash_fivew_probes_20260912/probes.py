"""Post-hoc five-W interventions. All matrix math uses column-vector convention."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
ROOT=Path(__file__).resolve().parents[2]

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')

def norm(z,g,eps): return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*g

def radial(d,z): return (d*z).sum(-1,keepdim=True)/z.square().sum(-1,keepdim=True).clamp_min(1e-20)*z

def trunc(x,r):
 u,s,v=torch.linalg.svd(x,full_matrices=False);return (u[:,:r]*s[:r])@v[:r]

def fold(f,w):return torch.cat([fi@wi for fi,wi in zip(f,w)],1)

def load_bank(checkpoint,native):
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 w=[state[f'fc.A.{i}'].float() for i in range(5)]
 f=list(native['fc.weight'].float().chunk(5,dim=1))
 assert len(w)==5 and all(a.shape==b.shape and torch.isfinite(a).all() for a,b in zip(w,f))
 return f,w

def variant(f,w,kind,rank=2,alpha=1.,layer=0,projector=None):
 eye=torch.eye(w[0].shape[0]);d=[x-eye for x in w]
 if kind=='full':return fold(f,w)
 if kind=='output_scale':
  assert alpha>0;return alpha*fold(f,w)
 if kind=='native':return torch.cat(f,1)
 if kind=='reparameterized':return torch.cat([fi+fi@di for fi,di in zip(f,d)],1)
 if kind in ('whole_rank','delta_rank'):
  return fold(f,[trunc(x if kind=='whole_rank' else x-eye,rank)+(0 if kind=='whole_rank' else eye) for x in w])
 if kind=='strength':return fold(f,[eye+alpha*x for x in d])
 if kind=='leave_out':return fold(f,[eye if i==layer else x for i,x in enumerate(w)])
 if kind=='only_layer':return fold(f,[x if i==layer else eye for i,x in enumerate(w)])
 if kind in ('fusion_top','fusion_complement'):
  out=[]
  for fi,di in zip(f,d):
   q=torch.linalg.svd(fi,full_matrices=False).Vh[:rank].T
   pd=q@(q.T@di);out.append(eye+(pd if kind=='fusion_top' else di-pd))
  return fold(f,out)
 if kind in ('shift_top','shift_complement'):
  assert projector is not None
  delta=fold(f,d);pd=projector@(projector.T@delta)
  return torch.cat(f,1)+(pd if kind=='shift_top' else delta-pd)
 raise ValueError(kind)

def export(a):
 start=time.monotonic();src=Path(a.native);native=load_file(str(src/'model.safetensors'))
 f,w=load_bank(a.checkpoint,native)
 q=None
 if a.projector:q=torch.load(a.projector,weights_only=True)['shift_basis'][:,:a.rank]
 effective=variant(f,w,a.kind,a.rank,a.alpha,a.layer,q)
 assert torch.isfinite(effective).all()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 assert not (out/'model.safetensors').exists(),'Refusing to overwrite an existing export'
 for p in src.iterdir():
  if p.is_file() and p.name!='model.safetensors':(out/p.name).symlink_to(p.resolve())
 native['fc.weight']=effective.to(native['fc.weight'].dtype).contiguous()
 save_file(native,str(out/'model.safetensors'))
 if a.hook:
  torch.save({'native_fc':torch.cat(f,1),'mode':a.hook},out/'hook.pt')
 put(out/'provenance.json',dict(kind=a.kind,rank=a.rank,alpha=a.alpha,layer=a.layer,hook=a.hook,
  native_weights=str((src/'model.safetensors').absolute()),checkpoint=str(Path(a.checkpoint).resolve()),checkpoint_sha256=digest(a.checkpoint),native_sha256=digest(src/'model.safetensors'),
  export_sha256=digest(out/'model.safetensors'),stored_fc_parameters=effective.numel(),mapper_parameters=sum(x.numel() for x in w),
  preparation_seconds=time.monotonic()-start,training_seconds=a.training_seconds,
  note='Static variants use dense folded fusion; no low-rank inference-kernel claim.'))

def geometry(a):
 start=time.monotonic();native=load_file(str(Path(a.native)/'model.safetensors'));f,w=load_bank(a.checkpoint,native)
 c=torch.load(a.calibration,weights_only=True);assert c['split']=='train' and c['provenance']
 h=c['adapted'].float();assert h.ndim==2 and h.shape[1]==sum(x.shape[1] for x in f) and torch.isfinite(h).all()
 assert len(c['token_keys'])==len(h) and len(set(c['token_keys']))==len(h)
 z0=h@torch.cat(f,1).T;z=h@fold(f,w).T;d=z-z0
 g=native['hidden_norm.weight'].float();eps=json.loads((Path(a.native)/'config.json').read_text())['rms_norm_eps']
 exact=norm(z,g,eps)-norm(z0,g,eps);s=(z0.square().mean(-1,keepdim=True)+eps).sqrt()
 jd=g*(d/s-z0*(z0*d).sum(-1,keepdim=True)/(z0.shape[-1]*s**3))
 result={'speedup':None,'timing_scope':'offline geometry only','calibration_provenance':c['provenance'],'tokens':len(h),
 'rms_epsilon':eps,'jacobian_relative_error':float((jd-exact).norm()/exact.norm().clamp_min(1e-20)),
 'radial_energy_fraction':float(radial(d,z0).square().sum()/d.square().sum().clamp_min(1e-20)),
 'postnorm_correction_rms':float(exact.square().mean().sqrt()),'layers':[]}
 gen=torch.Generator().manual_seed(42);pieces=[]
 for i,(fi,wi,hi) in enumerate(zip(f,w,h.chunk(5,1))):
  di=wi-torch.eye(wi.shape[0]);u,ds,_=torch.linalg.svd(di,full_matrices=False);_,fs,v=torch.linalg.svd(fi,full_matrices=False)
  k=min(a.rank,len(fs));qf=v[:k].T;qd=u[:,:k];qr=torch.linalg.qr(torch.randn(fi.shape[1],k,generator=gen)).Q
  result['layers'].append({'layer':i,'W_singular_values':torch.linalg.svdvals(wi).tolist(),'delta_singular_values':ds.tolist(),
   'F_singular_values':fs.tolist(),'condition_number':float(fs[0]/fs[-1].clamp_min(1e-30)),
   'subspace_rank':k,'overlap':float((qf.T@qd).square().sum()/k),'random_overlap':float((qf.T@qr).square().sum()/k),
   'principal_cosines':torch.linalg.svdvals(qf.T@qd).tolist()})
  pieces.append(hi@(fi@di).T)
 result['cancellation_ratio']=float(sum(x.square().sum() for x in pieces)/d.square().sum().clamp_min(1e-20))
 if 'base' in c:
  assert c['base_token_keys']==c['token_keys'],'Base/adapted tokens must be exactly aligned'
  base=c['base'].float();assert base.shape==h.shape and torch.isfinite(base).all()
  t=(h-base)@torch.cat(f,1).T
  cosine=lambda x,y:torch.nn.functional.cosine_similarity(x,y,dim=-1)
  result['shift_cosine_mean']=float(cosine(d,t).mean());result['shift_cosine_shuffled']=float(cosine(d,t[torch.randperm(len(t),generator=gen)]).mean())
  q=torch.linalg.svd(t,full_matrices=False).Vh[:a.rank].T
  torch.save({'shift_basis':q,'calibration_sha256':digest(a.calibration)},Path(a.out).with_suffix('.pt'))
 result['preparation_seconds']=time.monotonic()-start;put(a.out,result)

def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
 for cmd in ('export','geometry'):
  q=sub.add_parser(cmd);q.add_argument('--native',required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--out',required=True);q.add_argument('--rank',type=int,default=2)
  if cmd=='export':
   q.add_argument('--kind',required=True);q.add_argument('--alpha',type=float,default=1.);q.add_argument('--layer',type=int,default=0);q.add_argument('--projector');q.add_argument('--training-seconds',type=float,required=True)
   q.add_argument('--hook',choices=['full','native','radial','perpendicular'])
  else:q.add_argument('--calibration',required=True)
 a=p.parse_args();globals()[a.cmd](a)
if __name__=='__main__':main()
