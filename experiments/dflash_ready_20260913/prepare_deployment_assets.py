"""Stage SMALL existing 4B serving assets in the portable family; no servers/jobs."""
from pathlib import Path
import argparse,shutil,json
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args()
src=ROOT/'experiments/dflash_peak_deployment_20260912';dst=ROOT/'experiments/dflash_portable_deployment_20260913'
files=[(src/'setup/triple_bank.pt',dst/'setup/qwen4b_bank.pt')]
for sub in ['setup/router','setup/systems.json','setup/requests_oracle_trial0.json','setup/requests_learned_trial0.json','results/router.json','results/workload.json']:
 s=src/sub
 if s.is_dir():files += [(p,dst/sub/p.relative_to(s)) for p in s.rglob('*') if p.is_file()]
 else:files.append((s,dst/sub))
for s,d in files:
 print(s.relative_to(ROOT),'->',d.relative_to(ROOT),'exists=',s.exists())
 if a.execute:
  assert s.exists(),s;d.parent.mkdir(parents=True,exist_ok=True)
  if not d.exists():shutil.copy2(s,d)
