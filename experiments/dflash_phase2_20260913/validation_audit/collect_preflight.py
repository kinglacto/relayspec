"""Pull small auditable preflight records only; no tensors or verbose runtime logs."""
from pathlib import Path
import subprocess,json,tarfile
base=Path(__file__).resolve().parent
for node in ['node08','node09']:
 code="""from pathlib import Path
import tarfile
r=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');out=Path('/home/yashas.kotre/spec_decode/transfer_staging/phase2_NODE_records.tar.gz')
patterns=['validation_audit/*.json','validation_serving/**/*.json','validation_fits/*/summary.json','validation_eval/*.json','validation_geometry/*/summary.json','cache/*/preflight/summary.json']
with tarfile.open(out,'w:gz') as t:
 for pattern in patterns:
  for p in r.glob(pattern):t.add(p,arcname=str(p.relative_to(r)))
print(out.stat().st_size)
""".replace('NODE',node)
 r=subprocess.run(['ssh','yashas.kotre@turing.iiit.ac.in',f'ssh {node} python3 -'],input=code,text=True,capture_output=True,check=True);print(node,r.stdout.strip())
 archive=base/(node+'_records.tar.gz');subprocess.run(['scp','-q',f'yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/transfer_staging/phase2_{node}_records.tar.gz',str(archive)],check=True)
 dest=base/'results'/node;dest.mkdir(parents=True,exist_ok=True)
 with tarfile.open(archive) as t:t.extractall(dest,filter='data')
