from pathlib import Path
import io, shlex, subprocess, sys, tarfile
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
script='''from pathlib import Path
import tarfile,sys,io
files={}
for node in ['node08','node09']:
 base=Path('/scratch')/node/'yashas.kotre/spec_decode'
 for p in (base/'experiments/dflash_transformers_20260912/measurements').glob('*_full_frontier_repeat*.json'):
  rel=str(p.relative_to(base))
  if rel not in files or p.stat().st_mtime>files[rel].stat().st_mtime:files[rel]=p
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for rel,p in files.items():
  b=p.read_bytes();i=tarfile.TarInfo(rel);i.size=len(b);t.addfile(i,io.BytesIO(b))
'''
blob=subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','python3 -c '+shlex.quote(script)],timeout=90)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:t.extractall(root,filter='data')
