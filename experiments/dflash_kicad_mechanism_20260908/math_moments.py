"""Training-only moments of learned fusion correction; no evaluation data used."""
from pathlib import Path
import torch,json,time,hashlib
R=Path(__file__).resolve().parent;E=R.parent
def main():
 torch.set_num_threads(8);t0=time.perf_counter()
 source=E/'dflash_lora_rank_20260907/modules/full/fusion_r56/final.pt'
 state=torch.load(source,weights_only=True,map_location='cpu')
 a=next(v.float() for k,v in state.items() if 'fc.lora_A' in k)
 b=next(v.float() for k,v in state.items() if 'fc.lora_B' in k)
 # Accumulate in the rank-56 coefficient space; exact linear algebra, no dense covariance.
 moments={k:{'n':0,'sum':torch.zeros(a.shape[0],dtype=torch.float64),'cross':torch.zeros((a.shape[0],a.shape[0]),dtype=torch.float64)} for k in ['all','response']}
 files=sorted((E/'dflash_lora_objective_20260907/features/full').glob('*.pt'));assert len(files)==128
 for fi,p in enumerate(files):
  shard=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
  for x,h in zip(shard['rows'],shard['features']):
   z=h.float()@a.T
   for k,zz in [('all',z),('response',z[len(x['prompt_token_ids']):])]:
    zz=zz.double();m=moments[k];m['n']+=len(zz);m['sum']+=zz.sum(0);m['cross']+=zz.T@zz
  if fi%32==0:print('MOMENTS',fi,flush=True)
 out=R/'mechanism';out.mkdir(exist_ok=True)
 report={};g=b.double().T@b.double()
 for k,m in moments.items():
  mean=m['sum']/m['n'];mu=b.double()@mean;energy=(g*m['cross'].T).sum()/m['n'];mean_energy=mu.square().sum()
  report[k]={'tokens':m['n'],'mean_squared_correction':energy.item(),'constant_squared_norm':mean_energy.item(),'constant_energy_fraction':(mean_energy/energy).item(),'residual_energy_fraction':(1-mean_energy/energy).item()}
  torch.save(mu.float(),out/(k+'_mean.pt'))
 torch.save({'A':a,'B':b},out/'source_factors.pt')
 report.update(seconds=time.perf_counter()-t0,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),definition='mu=mean_training(BA h); E||BAh||^2=||mu||^2+E||BAh-mu||^2; all positions primary because fusion consumes prefix context')
 (out/'moments.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
