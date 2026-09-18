from pathlib import Path
import sys,subprocess,tarfile,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=R/'setup/rerun_code.tar.gz'
with tarfile.open(p,'w:gz') as t:
 for x in [*R.glob('*.py'),*R.glob('*.sh'),R/'README.md',*(R/'upstream').rglob('*.py'),R/'upstream/provenance.json']:
  t.add(x,arcname=str(x.relative_to(ROOT)),recursive=False)
remote='/home/yashas.kotre/spec_decode/tf_rerun_stage_20260912/code.tar.gz'
subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:'+remote],check=True)
for n in ['node08','node09']:print(n,c.ssh('ssh '+n+' '+shlex.quote('cd /tmp/yashas.kotre/spec_decode && tar xzf '+remote)))
