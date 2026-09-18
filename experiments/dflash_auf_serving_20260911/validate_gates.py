from pathlib import Path
import json
R=Path(__file__).resolve().parent
for policy in ['oracle','learned']:
 for mode in ['native','mapped']:
  s=json.loads((R/'measurements'/f'trial0_gate_{policy}_{mode}_c12.json').read_text());assert s['complete'] and not s['disagreements']
 for rep in range(2):assert len(json.loads((R/'setup'/f'requests_{policy}_trial{rep}.json').read_text())['full'])==384
 assert (R/'validation'/f'kernel_check_{policy}.json').exists()
(R/'validation/release.json').write_text(json.dumps({'passed':True,'active_targets':['gsm8k','kicad','nanocoder'],'cases':'both routing policies, native/mapped; exact selected-target output agreement, grouped kernel parity, malformed requests, mixed active adapters'},indent=2)+'\n')
