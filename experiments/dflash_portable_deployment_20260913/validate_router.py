from pathlib import Path
import json,numpy as np,torch
from safetensors.torch import load_file
from router import Router
R=Path(__file__).resolve().parent;router=Router(R/'setup/router');summary=json.loads((R/'results/router.json').read_text());expected={x['group_id']:x for x in summary['router_rows']};rows=json.loads((R/'setup/eval.json').read_text())
errors=[]
for row in rows:
 label,probs=router.predict(row['text']);ref=expected[row['group_id']];assert label==ref['selected'];errors.append(float(np.max(np.abs(np.array(probs)-ref['probabilities']))))
assert max(errors)<1e-10
bank=torch.load(R/'setup/triple_bank.pt',weights_only=True,map_location='cpu');assert bank['domains']==['math','kicad','nanocoder']
for i,d in enumerate(bank['domains']):
 w=load_file(str(R.parent/'dflash_transformers_20260912/assets'/f'{d}_maps_full.safetensors'))['fc.weight'];assert torch.equal(w,bank['weights'][i])
(R/'validation/router_runtime.json').write_text(json.dumps(dict(passed=True,rows=len(rows),max_probability_error=max(errors),exact_selected_fivew_bank=True),indent=2));print('ROUTER_AND_BANK_READY')
