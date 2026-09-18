import json,subprocess,sys
from pathlib import Path
E=Path(__file__).resolve().parent;R=E.parent;w=int(sys.argv[1]);stage=sys.argv[2] if len(sys.argv)>2 else 'initial';inv=json.loads((E/'inventory.json').read_text())
base=[sys.executable,str(E/'benchmark.py'),'--config',str(R/'setup/qwen4b.json'),'--domain','kicad','--methods','probe']
# Each new intervention gets its original two-prompt gate first; full release requires later manual review.
for name in (inv['needs_gate'][w::8] if stage=='initial' else []):
 subprocess.run(base+['--probe-export',str(R/'exports'/name),'--suite',name,'--phase','gate'],check=True)
# Already audited interventions: only previously missing prompt IDs, disjoint across eight workers.
if stage=='remaining':
 approval=json.loads((E/'full_release.json').read_text());assert approval['passed'] and set(inv['needs_gate'])<=set(approval['interventions'])
for name in (inv['released'] if stage=='initial' else inv['needs_gate']):
 if len(inv['remaining'][name][w::8])==0:continue
 subprocess.run(base+['--probe-export',str(R/'exports'/name),'--suite',name,'--phase','full','--worker',str(w),'--workers','8'],check=True)
