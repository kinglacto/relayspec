"""Read-only remote snapshots; keep prior experiment results untouched."""
import json,subprocess,shlex
from pathlib import Path
R=Path(__file__).resolve().parent
for node in ['node08','node09']:
 root=f'/scratch/{node}/yashas.kotre/spec_decode/experiments'
 code="""from pathlib import Path
import json
root=Path(ROOT)
patterns={
 'dflash_mse50_20260914':['queue/*mse100*.done','queue/*mse100*.failed','controller_status.json'],
 'dflash_mse100_20260914':['validation/**/*.json','validation_fits/**/*.json','cache/**/worker_*.json','cache/**/progress_*.json','paired/*/summary.json','paired/*/worker_*.json','paired/*/progress_*.json','modules/*/*.json','queue/*.done','queue/*.failed','controller_status.json','t4/*/manifest.json','t4/*/summary.json','t4/preflight_fits/*/summary.json','t4/fits/*/summary.json','t4/validation/*.json','t4/measurements/*.json'],
 'dflash_phase2_20260913':['runs/T1_sweep_decay7_n8192_a32_e3/*.json','measurements/T1_sweep_decay7_n8192_a32_e3*.json','validation_eval/T1_sweep_decay7_n8192_a32_e3*.json','runs/*mse100*/summary.json','runs/*mse100*/progress.json','validation_fits/*mse100*/summary.json','validation_eval/*mse100*.json','measurements/*mse100*.json'],
 'dflash_ready_20260913':['measurements/*mse100*.json']}
out={}
for family,globs in patterns.items():
 for pattern in globs:
  for p in (root/family).glob(pattern):
   try:out[str(p.relative_to(root))]=json.loads(p.read_text())
   except (ValueError,FileNotFoundError):pass
print(json.dumps(out))
""".replace('ROOT',repr(root))
 payload=json.loads(subprocess.check_output(['ssh','yashas.kotre@turing.iiit.ac.in','python3 -c '+shlex.quote(code)],text=True))
 for rel,value in payload.items():
  p=R/'results'/node/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2)+'\n')
 print(node,len(payload),'snapshots')
