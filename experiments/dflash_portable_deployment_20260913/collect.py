"""Copy small portable-serving measurements; never model files or verbose logs."""
from pathlib import Path
import io, shlex, subprocess, sys, tarfile

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / 'dflash_auf_scaling_20260912'))
import controller as c

script = '''from pathlib import Path
import io, sys, tarfile
files = {}
for node in ['node08', 'node09']:
 root = Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_portable_deployment_20260913'
 for folder in ['measurements', 'validation']:
  for p in (root/folder).glob('*.json'):
   rel = str(p.relative_to(root))
   if rel not in files or p.stat().st_mtime > files[rel].stat().st_mtime:
    files[rel] = p
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as t:
 for rel, p in files.items():
  b=p.read_bytes(); item=tarfile.TarInfo(rel); item.size=len(b)
  t.addfile(item, io.BytesIO(b))
'''
blob = subprocess.check_output(['ssh', c.USER + '@turing.iiit.ac.in', 'python3 -c ' + shlex.quote(script)], timeout=90)
with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as archive:
    names = archive.getnames()
    archive.extractall(R, filter='data')
print('Collected', len(names), 'portable serving JSON files')
