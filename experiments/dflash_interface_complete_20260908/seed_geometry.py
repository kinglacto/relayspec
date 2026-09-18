"""Compare compressed KiCad residual directions, invariant to factor rotations."""
from pathlib import Path
import torch,json,itertools
from safetensors.torch import load_file
R=Path(__file__).resolve().parent

def main():
 f={42:load_file(R/'setup/kicad_fusion_r2.safetensors')}
 for seed in [43,44]:f[seed]=load_file(R/'modules'/f'kicad_s{seed}'/'fusion_svd2/factors.safetensors')
 out={}
 for s,t in itertools.combinations(f,2):
  a,b=f[s]['A'].double(),f[s]['B'].double();c,d=f[t]['A'].double(),f[t]['B'].double();ql=torch.linalg.qr(b).Q;rl=torch.linalg.qr(d).Q;qr=torch.linalg.qr(a.T).Q;rr=torch.linalg.qr(c.T).Q
  inner=torch.trace((b.T@d)@(c@a.T));norm1=torch.trace((b.T@b)@(a@a.T)).sqrt();norm2=torch.trace((d.T@d)@(c@c.T)).sqrt()
  out[f'{s}/{t}']={'left_principal_angle_cosines':torch.linalg.svdvals(ql.T@rl).tolist(),'right_principal_angle_cosines':torch.linalg.svdvals(qr.T@rr).tolist(),'raw_update_cosine':float(inner/(norm1*norm2))}
 (R/'results/kicad_seed_geometry.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
