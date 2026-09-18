"""Check persisted preflight feature positions and shapes before fitting/capture."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
import torch
pair=sys.argv[1];c=config(pair);root=run(pair)/'preflight_features';m=read(root/'manifest.json');fp=fingerprint(pair)
assert m['complete'] and m['fingerprint']==fp and len(m['rows'])==5
for r in m['rows']:
 for role in ['target','source']:
  x=torch.load(root/(digest(r['id'])+'_'+role+'.pt'),weights_only=True)
  assert x['fingerprint']==fp and x['positions']==r[role+'_positions']
  h=x['features'];assert h.shape==(len(x['positions']),5*c[role+'_width_expected']) and h.dtype==torch.bfloat16 and torch.isfinite(h).all()
  assert x['positions']==sorted(set(x['positions'])) and min(x['positions'])>=0 and max(x['positions'])<len(r[role+'_ids'])
 assert len(r['target_positions'])==len(r['source_positions'])>0
 print(r['id'],len(r['target_ids']),r['prompt_length'],len(r['target_positions']),r['scope'])
print('Finite BF16 paired features, correct widths, ordered in-range positions, matching row counts.')
