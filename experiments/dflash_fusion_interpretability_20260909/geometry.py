"""Gauge-invariant low-rank geometry and matching target-residual subspaces."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'dflash_coding_diagnosis_20260909'))
from probe_model import *
from safetensors.torch import load_file
import itertools

def main():
 records=[];spaces=[];deltas=[]
 for d,name in enumerate(DOMAINS):
  A,B=factors(d);QB,RB=torch.linalg.qr(B,mode='reduced');QA,RA=torch.linalg.qr(A.T,mode='reduced');u,s,vh=torch.linalg.svd(RB@RA.T,full_matrices=False);U=QB@u;V=QA@vh.T;D=B@A;spaces.append((U,V));deltas.append(D)
  assert torch.allclose((U*s)@V.T,D,atol=2e-5,rtol=2e-4)
  energy=s.square();layer=[]
  target=load_file(str(ADAPTERS[d]/'adapter_model.safetensors'),device='cuda') if d<3 else None
  for k,l in enumerate([1,9,17,25,33]):
   delta=D[:,k*2560:(k+1)*2560];item={'layer':l,'fraction_fusion_parameter_energy':float(delta.square().sum()/D.square().sum())}
   if target is not None:
    keys=[key for key in target if f'.layers.{l}.' in key and 'lora_B' in key and ('.o_proj.' in key or '.down_proj.' in key)]
    C=torch.cat([target[key].float() for key in keys],dim=1);q,sv,_=torch.linalg.svd(C,full_matrices=False);rank=int((sv>sv.max()*1e-6).sum());q=q[:,:rank]
    overlap=float((delta@q).square().sum()/delta.square().sum());item.update(target_keys=keys,target_output_subspace_rank=rank,mapper_sensitivity_in_target_subspace=overlap,isotropic_reference=rank/2560,enrichment=overlap/(rank/2560))
   layer.append(item)
  records.append({'domain':name,'singular_values':s.tolist(),'energy_top1':float(energy[:1].sum()/energy.sum()),'energy_top2':float(energy[:2].sum()/energy.sum()),'energy_top8':float(energy[:8].sum()/energy.sum()),'effective_rank_entropy':float(torch.exp(-((energy/energy.sum()).clamp_min(1e-30).log()*(energy/energy.sum())).sum())),'frobenius_norm':float(torch.linalg.vector_norm(D)),'layers':layer})
 pairs=[]
 for i,j in itertools.combinations(range(4),2):
  pairs.append({'domains':[DOMAINS[i],DOMAINS[j]],'delta_cosine':float((deltas[i]*deltas[j]).sum()/(deltas[i].norm()*deltas[j].norm())),'output_top2_overlap':float((spaces[i][0][:,:2].T@spaces[j][0][:,:2]).square().sum()/2),'input_top2_overlap':float((spaces[i][1][:,:2].T@spaces[j][1][:,:2]).square().sum()/2),'output_top8_overlap':float((spaces[i][0][:,:8].T@spaces[j][0][:,:8]).square().sum()/8)})
 put(OUT/'results/geometry.json',{'domains':records,'cross_domain':pairs,'definition':'SVD of BA via thin QR; invariant to factor gauge. Target alignment measures mapper sensitivity in the same-layer o/down LoRA output span in target residual coordinates. It is not an angle between unrelated raw A/B factors. CS has no target LoRA factors.'})
if __name__=='__main__':main()
