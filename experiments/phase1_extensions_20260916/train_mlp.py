"""Reuse Phase1's exact AUF32 data loop, masks, loss and optimizer; change only fc."""
import argparse,sys,os,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
p=argparse.ArgumentParser();p.add_argument('--domain',choices=['math','kicad','nanocoder'],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
os.environ['SD_DOMAIN']=a.domain;os.environ['SD_OBJECTIVE']='auf'
sys.path.insert(0,str(HERE))
from modules import IdentityMapper
sys.path.insert(0,str(HERE.parent/'dflash_auf32_20260912'))
import train as canonical
import model as canonical_model
import torch
from types import SimpleNamespace
if not a.preflight:
 gate=json.loads((HERE/'validation'/f'{a.domain}_mlp_train.json').read_text());assert gate['passed'] and gate['manual_audit']
original_build=canonical_model.build
outroot=HERE/('validation_fits/mlp' if a.preflight else 'mlp')
def build(kind):
 raw,cfg=original_build('maps_full');base=raw.draft_model.fc.base
 raw.draft_model.fc=IdentityMapper(base,5,mlp=True,rank=256).cuda()
 assert all(not v.requires_grad for n,v in raw.draft_model.named_parameters() if not n.startswith('fc.'))
 return raw,cfg
def export(raw,cfg,kind,dst):
 dst.mkdir(parents=True,exist_ok=True)
 torch.save({k:v.detach().cpu() for k,v in raw.draft_model.fc.state_dict().items()},dst/'mapper.pt')
 (dst/'config.json').write_text(json.dumps(dict(domain=a.domain,architecture='five identity maps plus width256 residual SiLU branches',objective='existing AUF32',base_draft='model_staging/dflash_qwen3_4b/draft'),indent=2))
canonical.build=build;canonical.export=export;canonical.R=outroot
canonical.PREV=HERE.parent/'dflash_decay32_20260912'
args=SimpleNamespace(kind='maps_full',tag=a.domain,output_tag=a.domain,seed=42,epochs=1,lr=1e-4,max_steps=1 if a.preflight else 0,snapshot_every=1000000)
canonical.main(args)
if int(os.environ['LOCAL_RANK'])==0:
 f=outroot/'modules'/a.domain/'maps_full/summary.json';summary=json.loads(f.read_text());summary.update(initialization='Identity W, Xavier A, zero B',architecture='five residual MLP maps; bottleneck256',preflight_only=a.preflight,objective='AUF first error inclusive; pinned parent implementation');f.write_text(json.dumps(summary,indent=2))
