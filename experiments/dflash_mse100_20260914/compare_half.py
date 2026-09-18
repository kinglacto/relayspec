"""Verify dense features reproduce existing Transformers MSE50 labels exactly."""
import argparse,json
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args();r=Path(__file__).resolve().parent
old=torch.load(r.parent/'dflash_mse50_20260914/validation'/a.domain/'00000.pt',weights_only=True,mmap=True)['rows']
new=torch.load(r/'validation'/a.domain/'00000.pt',weights_only=True,mmap=True)['rows'];by={x['token_hash']:x for x in new};audit=[]
for x in old:
 y=by[x['token_hash']];assert y['positions']==list(range(y['prompt_length']+y['response_length']))
 z={k:bool(torch.equal(x[k],y[k][x['positions']])) for k in ['adapted','base']};assert all(z.values()),z
 audit.append({'token_hash':x['token_hash'],'shared_positions':len(x['positions']),'exact':z})
p=r/'validation'/a.domain/'half_reference.json';p.write_text(json.dumps({'complete':True,'audit':audit},indent=2));print(p.read_text())
