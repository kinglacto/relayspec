"""Training-only geometry and folded / hook-based causal interventions."""
import argparse,shutil
import torch
from safetensors.torch import save_file,load_file
from common import *
from plan import cell

def truncate(w,r):
 u,s,v=torch.linalg.svd(w,full_matrices=False);r=min(r,len(s));return (u[:,:r]*s[:r])@v[:r]
def geometry(c,preflight=False):
 from data import Cache
 from assets import tensor
 gain=tensor(path(c['source_draft']),'hidden_norm.weight').float().cuda();eps=read(path(c['source_draft'])/'config.json')['rms_norm_eps']
 def norm(z):return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*gain
 fused_predictions={}
 cache=Cache(c,8 if preflight else 4096,root=path(c['cache_root'])/'preflight' if preflight else None);root=R/('validation_geometry' if preflight else 'geometry')/c['pair'];root.mkdir(parents=True,exist_ok=True);all_stats={}
 # Paired training positions only, never held-out evaluation features.
 records=[cache.load(i) for i in range(8 if preflight else 64)]
 x=torch.cat([r['paired_target'][:16] for r in records]).float().cuda()
 y=torch.cat([r['paired_source'][:16] for r in records]).float().cuda()
 svd_cache={'delta':[],'fusion_directions':[]}
 for loss in (['auf'] if preflight else ['mse','auf','decay7']):
  f=R/('validation_fits' if preflight else 'runs')/cell(c['pair'],'fivew',loss)/'interface.pt';z=torch.load(f,weights_only=True);w=z['maps'].float().cuda();w0=z['initial'].float().cuda();fusion=z['fusion'].float().cuda();ds,dt=w.shape[1:];stats=[]
  for i in range(5):
   h=x[:,i*dt:(i+1)*dt];ref=y[:,i*ds:(i+1)*ds];pred=h@w[i].T;delta=w[i]-w0[i];f_i=fusion[:,i*ds:(i+1)*ds]
   entry={'layer':i,'relative_feature_mse':float(((pred-ref).square().sum(-1)/ref.square().sum(-1).clamp_min(1e-6)).mean()),'source_cosine':float(torch.nn.functional.cosine_similarity(pred,ref).mean())}
   for label,m in [('W',w[i]),('delta',delta),('fused_delta',f_i@delta)]:
    if label=='delta' and loss=='auf':
     uu,sv,vv=torch.linalg.svd(m,full_matrices=False);svd_cache['delta'].append({'u':uu[:,:128].cpu(),'s':sv[:128].cpu(),'v':vv[:128].cpu()})
    else:sv=torch.linalg.svdvals(m)
    energy=sv.square();entry[label+'_energy']={str(r):float(energy[:r].sum()/energy.sum().clamp_min(1e-20)) for r in [1,2,32,128]};entry[label+'_frobenius']=float(m.norm())
   u,sv,v=torch.linalg.svd(f_i@delta,full_matrices=False);direction=v[:min(32,len(v))];P=direction.T@direction
   if loss=='auf':svd_cache['fusion_directions'].append(direction.cpu())
   # Right-singular directions live in target-input space, not source output space.
   corrected=h@delta.T;restricted=(h@P)@delta.T
   entry['rank32_activation_correction_energy']=float(restricted.square().sum()/corrected.square().sum().clamp_min(1e-20))
   stats.append(entry)
  folded=torch.cat([fi@wi for fi,wi in zip(fusion.chunk(5,1),w)],1)
  prediction=norm(x@folded.T);reference=norm(y@fusion.T);fused_predictions[loss]=prediction
  all_stats[loss]={'layers':stats,'relative_context_mse':float(((prediction-reference).square().sum(-1)/reference.square().sum(-1).clamp_min(1e-6)).mean())}
 svd_cache['contract_sha256']=revision(c);torch.save(svd_cache,root/'svd_cache.pt')
 comparison={loss:float(torch.nn.functional.cosine_similarity(fused_predictions['auf'],value).mean()) for loss,value in fused_predictions.items()}
 put(root/'summary.json',{'contract_sha256':revision(c),'training_positions':len(x),'sample_ids':[r['id'] for r in records],'losses':all_stats,'fused_cosine_to_auf':comparison,'interpretation':'descriptive geometry; intervention speed measured separately'})

def export_probe(c,mode,preflight=False):
 run=R/('validation_fits' if preflight else 'runs')/cell(c['pair'],'fivew','auf');obj=torch.load(run/'interface.pt',weights_only=True)
 w=obj['maps'].float().cuda();w0=obj['initial'].float().cuda();f=obj['fusion'].float().cuda();dt=w.shape[-1]
 dest=R/('validation_probes' if preflight else 'probes')/c['pair']/mode;dest.mkdir(parents=True,exist_ok=True)
 if mode.startswith('delta'):
  r=int(mode[5:]);cached=torch.load(R/('validation_geometry' if preflight else 'geometry')/c['pair']/'svd_cache.pt',weights_only=True);assert cached['contract_sha256']==revision(c)
  new=torch.stack([a+(part['u'][:,:r].cuda()*part['s'][:r].cuda())@part['v'][:r].cuda() for a,part in zip(w0,cached['delta'])]) if r<=128 else torch.stack([a+truncate(b-a,r) for a,b in zip(w0,w)])
 elif mode.startswith('restore'):
  i=int(mode[7:]);assert 0<=i<5;new=w.clone();new[i]=w0[i]
 elif mode in ['fusion_remove','random_remove']:
  new=[];rng=torch.Generator(device='cuda').manual_seed(42)
  for i,(wi,base,fi) in enumerate(zip(w,w0,f.chunk(5,1))):
   delta=wi-base;rank=min(32,dt)
   if mode=='fusion_remove':q=torch.load(R/('validation_geometry' if preflight else 'geometry')/c['pair']/'svd_cache.pt',weights_only=True)['fusion_directions'][i].cuda().T
   else:q=torch.linalg.qr(torch.randn(dt,rank,device='cuda',generator=rng)).Q
   new.append(base+delta-(delta@q)@q.T)
  new=torch.stack(new)
 elif mode in ['radial','perpendicular','hook_control']:
  new=w;initial=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),w0)],1).cpu()
  torch.save({'initial':initial,'mode':mode},dest/'hook.pt')
 else:raise ValueError(mode)
 folded=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),new)],1)
 save_file({'fc.weight':folded.to(torch.bfloat16).cpu().contiguous()},str(dest/'overrides.safetensors'))
 ec=read(run/'export/export.json');ec.update(probe=mode,parent_export_sha256=sha(run/'export/overrides.safetensors'));put(dest/'export.json',ec)
 put(dest/'provenance.json',{'contract_sha256':revision(c),'raw_checkpoint_sha256':sha(run/'interface.pt'),'code_sha256':code_hashes(),'runtime':'folded' if not (dest/'hook.pt').exists() else 'explicit_hook','projection_rank':32 if mode.endswith('remove') else None})

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();c=config(a.config)
 if not a.preflight:release(c,'probe')
 if a.mode=='geometry':geometry(c,a.preflight)
 else:export_probe(c,a.mode,a.preflight)
if __name__=='__main__':main()
