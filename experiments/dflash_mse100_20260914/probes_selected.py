"""Selected 8k T1 checkpoints: training-only geometry and causal probe exports.
Reuses Phase2's linear intervention definitions and upstream runtime. No fitting.
Full geometry/export requires a separate reviewed receipt; no automatic release.
"""
import argparse,hashlib,json,random,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
import torch
from safetensors.torch import save_file,load_file
from common import R,config,read,put,path,revision,sha,code_hashes
from data import Cache
from assets import tensor
CELLS={'mse':'T1_mse50_n8192_e3_lr0.001','auf':'T1_sweep_auf_n8192_a32_e3','decay7':'T1_sweep_decay7_n8192_a32_e3'}
MODES=['delta1','delta2','delta32','delta128','radial','perpendicular','fusion_remove','random_remove']+['restore'+str(i) for i in range(5)]+['hook_control','unmodified']
def load(c,loss):
 run=R/'runs'/CELLS[loss];s=read(run/'summary.json')
 assert s['complete'] and s['examples']==8192 and s['updates']==3072
 assert s['contract_sha256']==revision(c)
 obj=torch.load(run/'interface.pt',map_location='cpu',weights_only=True,mmap=True)
 assert obj['maps'].shape==(5,2560,4096)
 return {k:v.float().cuda() for k,v in obj.items()},run

def geometry(c,preflight):
 cache=Cache(c,8192,root=HERE.parent/'dflash_mse50_20260914/cache/prompt_response/T1')
 # Fixed training records and segment-stratified positions, not evaluation prompts.
 n=8 if preflight else 64;records=[];xs=[];ys=[];segments=[]
 for i in range(n):
  r=cache.load(i);assert r['fraction']==.5 and r['segment']=='prompt_response'
  chosen=[]
  for segment in ['prompt','response']:
   ix=[j for j,p in enumerate(r['positions']) if (p<r['prompt_length'])==(segment=='prompt')]
   rng=random.Random(int(hashlib.sha256((r['id']+segment+':probe42').encode()).hexdigest()[:16],16))
   selected=sorted(rng.sample(ix,min(64,len(ix))))
   chosen+=selected;segments.extend([segment]*len(selected))
  xs.append(r['paired_target'][chosen]);ys.append(r['paired_source'][chosen]);records.append({'id':r['id'],'positions':[r['positions'][j] for j in chosen]})
 x=torch.cat(xs).float().cuda();y=torch.cat(ys).float().cuda()
 gain=tensor(path(c['source_draft']),'hidden_norm.weight').float().cuda();eps=read(path(c['source_draft'])/'config.json')['rms_norm_eps']
 def norm(z):return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*gain
 def energy(s):
  e=s.square();return {str(k):float(e[:k].sum()/e.sum().clamp_min(1e-20)) for k in [1,2,32,128]}
 indices={s:torch.tensor([i for i,v in enumerate(segments) if v==s],device='cuda') for s in ['prompt','response']}
 summary={};svds={'contract_sha256':revision(c),'delta':[],'fusion_directions':[]};parents={};initial_reference=None;fusion_reference=None
 for loss in CELLS:
  z,run=load(c,loss);w,w0,f=z['maps'],z['initial'],z['fusion'];parents[loss]=sha(run/'interface.pt');layers=[]
  if initial_reference is None:initial_reference=w0.clone();fusion_reference=f.clone()
  else:assert torch.equal(w0,initial_reference) and torch.equal(f,fusion_reference), 'Loss comparison initializers/frozen fusion differ'
  for i in range(5):
   hi=x[:,i*4096:(i+1)*4096];yi=y[:,i*2560:(i+1)*2560];delta=w[i]-w0[i];fi=f[:,i*2560:(i+1)*2560]
   entry={'layer':i,'segments':{}}
   for label,m in [('W',w[i]),('delta',delta),('fused_delta',fi@delta)]:
    if loss=='auf' and label in ['delta','fused_delta']:
     u,s,v=torch.linalg.svd(m,full_matrices=False)
     if label=='delta':svds['delta'].append({'u':u[:,:128].cpu(),'s':s[:128].cpu(),'v':v[:128].cpu()})
     else:svds['fusion_directions'].append(v[:32].cpu())
    else:s=torch.linalg.svdvals(m)
    entry[label+'_matrix_energy']=energy(s)
   pred=hi@w[i].T;correction=hi@(fi@delta).T
   for segment,ix in indices.items():
    a=pred[ix];b=yi[ix];q=correction[ix]
    # Eigenvalues of C^T C equal squared singular values of actual corrections.
    eigen=torch.linalg.eigvalsh(q.T@q).clamp_min(0).flip(0)
    entry['segments'][segment]={'positions':len(ix),'relative_feature_mse':float(((a-b).square().sum(-1)/b.square().sum(-1).clamp_min(1e-6)).mean()),'source_cosine':float(torch.nn.functional.cosine_similarity(a,b).mean()),'activation_correction_energy':{str(k):float(eigen[:k].sum()/eigen.sum().clamp_min(1e-20)) for k in [1,2,32,128]}}
   layers.append(entry)
  fused=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),w)],1);prediction=norm(x@fused.T);reference=norm(y@f.T)
  summary[loss]={'layers':layers,'segments':{s:{'positions':len(ix),'relative_context_mse':float(((prediction[ix]-reference[ix]).square().sum(-1)/reference[ix].square().sum(-1).clamp_min(1e-6)).mean())} for s,ix in indices.items()}}
 out=HERE/('validation_geometry' if preflight else 'geometry')/'selected8k';out.mkdir(parents=True,exist_ok=True)
 svds['parents']=parents;torch.save(svds,out/'svd_cache.pt')
 put(out/'summary.json',{'complete':True,'preflight':preflight,'cells':CELLS,'parents':parents,'contract_sha256':revision(c),'probe_code_sha256':sha(Path(__file__)),'training_records':records,'positions':len(x),'sampling':'first 8 or 64 training records; fixed random up to64 available MSE50 positions per prompt and response segment per record; pooled within each segment','losses':summary,'interpretation':'Descriptive weight/activation geometry, not an inference speed or acceptance measurement.'})

def export(c,mode,preflight):
 z,run=load(c,'auf');w,w0,f=z['maps'],z['initial'],z['fusion']
 geo=HERE/('validation_geometry' if preflight else 'geometry')/'selected8k'
 cached=torch.load(geo/'svd_cache.pt',weights_only=True,map_location='cpu');assert cached['parents']['auf']==sha(run/'interface.pt') and cached['contract_sha256']==revision(c)
 out=R/('validation_probes' if preflight else 'probes')/'T1'/('selected8k_'+mode);out.mkdir(parents=True,exist_ok=True)
 if mode.startswith('delta'):
  rank=int(mode[5:]);new=torch.stack([a+(d['u'][:,:rank].cuda()*d['s'][:rank].cuda())@d['v'][:rank].cuda() for a,d in zip(w0,cached['delta'])])
 elif mode.startswith('restore'):
  new=w.clone();new[int(mode[7:])]=w0[int(mode[7:])]
 elif mode in ['fusion_remove','random_remove']:
  rng=torch.Generator(device='cuda').manual_seed(42);parts=[]
  for wi,base,v in zip(w,w0,cached['fusion_directions']):
   q=v.cuda().T if mode=='fusion_remove' else torch.linalg.qr(torch.randn(4096,32,device='cuda',generator=rng)).Q
   delta=wi-base;parts.append(base+delta-(delta@q)@q.T)
  new=torch.stack(parts)
 else:
  new=w
  if mode in ['radial','perpendicular','hook_control']:
   initial=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),w0)],1).cpu();torch.save({'initial':initial,'mode':mode},out/'hook.pt')
 folded=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),new)],1);assert torch.isfinite(folded).all()
 exported=folded.to(torch.bfloat16).cpu().contiguous()
 if mode=='unmodified':assert torch.equal(exported,load_file(str(run/'export/overrides.safetensors'))['fc.weight']), 'Unmodified export differs from parent'
 save_file({'fc.weight':exported},str(out/'overrides.safetensors'))
 ec=read(run/'export/export.json');ec.update(probe='selected8k_'+mode,parent_export_sha256=sha(run/'export/overrides.safetensors'));put(out/'export.json',ec)
 put(out/'provenance.json',{'preflight':preflight,'raw_checkpoint_sha256':sha(run/'interface.pt'),'probe_code_sha256':sha(Path(__file__)),'contract_sha256':revision(c),'base_code_sha256':code_hashes(),'mode':mode,'projection_rank':32 if mode.endswith('remove') else None,'definition':'AUF8192 final checkpoint; delta is W-W0. Matrix truncation/removal choices fixed before inference evaluation.'})
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',required=True,choices=['geometry']+MODES);p.add_argument('--preflight',action='store_true');a=p.parse_args();c=config(a.config);assert c['pair']=='T1'
 torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
 if not a.preflight:
  receipt=read(HERE/'validation/selected8k_probes_approved.json');assert receipt['approved'] and receipt['probe_code_sha256']==sha(Path(__file__))
 if a.mode=='geometry':geometry(c,a.preflight)
 else:export(c,a.mode,a.preflight)
if __name__=='__main__':main()
