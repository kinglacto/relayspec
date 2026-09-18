from common import *
import argparse
from safetensors.torch import load_file,save_file
p=argparse.ArgumentParser();p.add_argument('--domain');p.add_argument('--examples',type=int);p.add_argument('--anchors',type=int);a=p.parse_args()
tag=f'{a.domain}_n{a.examples}_a{a.anchors}';s=load_file(str(R/'exports'/tag/'body_r128/model.safetensors'))
keys=[k for k in s if k.endswith('.weight') and k!='fc.weight' and any('.'+n+'.' in k for n in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])];assert len(keys)==35
name=f'scale_body_n{a.examples}_a{a.anchors}';dst=R.parent/'dflash_transformers_20260912/assets'/f'{a.domain}_{name}.safetensors';save_file({k:s[k] for k in keys},str(dst))
put(R/'setup'/f'{tag}_body_export.json',dict(asset=str(dst),sha256=sha(dst),train=json.loads((R/'modules'/tag/'body_r128/summary.json').read_text())))
