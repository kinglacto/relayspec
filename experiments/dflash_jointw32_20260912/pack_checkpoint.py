from common import *
import argparse
from safetensors.torch import load_file,save_file
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--kind',required=True);a=p.parse_args();tag=a.domain+'_'+a.kind
s=load_file(str(R/'exports'/tag/a.kind/'model.safetensors'))
keys=[k for k in s if k.endswith('.weight') and k!='fc.weight' and any('.'+n+'.' in k for n in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])] if a.kind=='body_r128' else ['fc.weight']
assert len(keys)==(35 if a.kind=='body_r128' else 1)
name='joint32_'+a.kind;dst=R.parent/'dflash_transformers_20260912/assets'/f'{a.domain}_{name}.safetensors'
save_file({k:s[k] for k in keys},str(dst))
put(R/'setup'/f'{tag}_export.json',dict(asset=str(dst),sha256=sha(dst),train=json.loads((R/'modules'/tag/a.kind/'summary.json').read_text())))
