"""Training-only activation error curves; rank choice never uses evaluation speed."""
from pathlib import Path
import argparse,json,sys,time
import torch
from safetensors.torch import load_file
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_fivew_probes_20260912'))
from probes import load_bank,fold,norm,digest
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args();d=a.domain;start=time.perf_counter();torch.set_num_threads(2)
native=root/'model_staging/dflash_qwen3_4b/draft';checkpoint=root/f'experiments/dflash_auf32_20260912/modules/{d}_maps_full/maps_full/final.pt';cal=R/f'calibration/{d}.pt'
state=load_file(str(native/'model.safetensors'));f,w=load_bank(checkpoint,state);c=torch.load(cal,weights_only=True);h=c['adapted'].float();assert c['split']=='train'
z0=h@torch.cat(f,1).T;z=h@fold(f,w).T;g=state['hidden_norm.weight'].float();eps=json.loads((native/'config.json').read_text())['rms_norm_eps'];nz=norm(z,g,eps);n0=norm(z0,g,eps);den=(nz-n0).square().sum().clamp_min(1e-20);dim=w[0].shape[0]
ranks=[r for r in [1,2,4,8,16,32,64,128,256,512,1024,2048,dim] if r<=dim];ranks=sorted(set(ranks));approx={r:z0.clone() for r in ranks};f_ranks=[];weight_errors={r:0. for r in ranks};dnorm=0.
for fi,wi,hi in zip(f,w,h.chunk(5,1)):
 di=wi-torch.eye(dim);u,s,v=torch.linalg.svd(di,full_matrices=False);dnorm+=float(s.square().sum())
 fs=torch.linalg.svdvals(fi);f_ranks.append(int(torch.searchsorted(fs.square().cumsum(0)/fs.square().sum(),.5))+1)
 for r in ranks:
  approx[r]+=((hi@v[:r].T)*s[:r])@(fi@u[:,:r]).T;weight_errors[r]+=float(s[r:].square().sum())
curves=[]
for r in ranks:
 curves.append(dict(rank=r,relative_weight_squared_error=weight_errors[r]/dnorm,relative_postfusion_squared_error=float((approx[r]-z).square().sum()/(z-z0).square().sum()),relative_postnorm_squared_error=float((norm(approx[r],g,eps)-nz).square().sum()/den)))
# A screening target, not a claim about98% latency preservation.
selected=next(x['rank'] for x in curves if x['relative_postnorm_squared_error']<=.02)
t=(h-c['base'].float())@torch.cat(f,1).T;_,ss,v=torch.linalg.svd(t,full_matrices=False);shift_rank=int(torch.searchsorted(ss.square().cumsum(0)/ss.square().sum(),.9))+1
projectors=R/f'results/{d}_calibration_projectors.pt';torch.save(dict(shift_basis=v.T,calibration_sha256=digest(cal)),projectors)
out=dict(domain=d,calibration_sha256=digest(cal),checkpoint_sha256=digest(checkpoint),split='train',tokens=len(h),curves=curves,selected_delta_rank=selected,delta_rule='Smallest screened rank with normalized-correction squared error<=.02; live98% latency retention must still be measured.',selected_fusion_rank=max(f_ranks),fusion_rank_per_layer_50pct_energy=f_ranks,fusion_rule='Common rank = maximum of per-layer ranks capturing50% of frozen fusion squared singular energy.',selected_shift_rank=shift_rank,shift_rule='90% of uncentered paired fused target-shift squared singular energy.',projectors=str(projectors.relative_to(root)),preparation_seconds=time.perf_counter()-start)
(R/f'results/{d}_rank_calibration.json').write_text(json.dumps(out,indent=2))
