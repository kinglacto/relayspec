"""One actual AUF batch backward, effective-fusion gradient; never optimizer training."""
from pathlib import Path
import os,sys,argparse,json
import torch
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--out',required=True);a=p.parse_args()
os.environ.update(SD_DOMAIN=a.domain,SD_OBJECTIVE='auf',SD_EXAMPLES='4096',SD_ANCHORS='32')
sys.path.insert(0,str(ROOT/'experiments/dflash_scaling_transformers_20260912'))
from model import build
from train import batches
# Use scaling reader's canonical manifest (read function global R explicitly).
batches.__globals__['R']=ROOT/'experiments/dflash_scaling_transformers_20260912'
torch.manual_seed(42);m,cfg=build('maps_full');checkpoint=ROOT/f'experiments/dflash_auf32_20260912/modules/{a.domain}_maps_full/maps_full/final.pt'
s=torch.load(checkpoint,map_location='cuda',weights_only=True);m.draft_model.load_state_dict(s,strict=False)
fc=m.draft_model.fc;f=torch.stack(list(fc.base.float().chunk(5,1)));w=torch.stack([x.float() for x in fc.A]);g=fc.merged().detach()
m.draft_model.fc=torch.nn.Linear(g.shape[1],g.shape[0],bias=False,device='cuda',dtype=torch.float32);m.draft_model.fc.weight=torch.nn.Parameter(g)
ids,h,mask=next(batches(a.domain,0,0,2));torch.manual_seed(42000)
with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=m(ids,h,mask,collect_detailed_metrics=False)
assert torch.isfinite(loss);loss.backward();gradient=m.draft_model.fc.weight.grad;assert torch.isfinite(gradient).all()
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
torch.save({'F':f.detach().cpu(),'W':w.detach().cpu(),'H':torch.stack(list(gradient.detach().cpu().chunk(5,1))),'objective':'auf','provenance':{'checkpoint':str(checkpoint),'loss':float(loss),'seed':42000,'batch':'first canonical scaling microbatch rank0, epoch0','anchors':32,'optimizer_state':'no optimizer; one actual objective gradient','token_ids':ids.cpu().tolist()}},out)
