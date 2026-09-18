from pathlib import Path
import sys,tarfile,subprocess,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=R/'setup/code.tar.gz'
with tarfile.open(p,'w:gz') as f:
 for x in R.rglob('*'):
  if x.is_file() and x.suffix in ['.py','.sh','.json','.md'] and not any(k in x.parts for k in ['__pycache__','measurements','assets']):f.add(x,arcname=str(x.relative_to(ROOT)),recursive=False)
remote='/home/yashas.kotre/spec_decode/transformers_20260912_code.tar.gz'
subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:'+remote],check=True)
print(c.ssh('ssh node09 '+shlex.quote('cd /tmp/yashas.kotre/spec_decode && tar xzf '+remote)))
