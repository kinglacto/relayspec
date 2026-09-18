from pathlib import Path
import tarfile,subprocess,sys,shlex,json
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
stage='/home/yashas.kotre/spec_decode/decay32_stage_20260912'
c.ssh('mkdir -p '+stage)
up=R.parent/'dflash_lora_objective_20260907/upstream/SpecForge'
with tarfile.open(R/'setup/code.tar.gz','w:gz') as t:
 for p in [*R.glob('*.py'),*R.glob('*.sh'),*R.glob('*.md'),*(R/'setup').glob('*.json')]:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 for p in up.rglob('*.py'):
  if '.git' not in p.parts:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 t.add(up/'LICENSE',arcname=str((up/'LICENSE').relative_to(ROOT)))
subprocess.run(['scp',str(R/'setup/code.tar.gz'),c.USER+'@turing.iiit.ac.in:'+stage+'/code.tar.gz'],check=True)
for n in ['node08','node09']:print(n,c.ssh('ssh '+n+' '+shlex.quote('cd /tmp/yashas.kotre/spec_decode && tar xzf '+stage+'/code.tar.gz')))
# Reuse the exact original PCA initialization for five-BA checkpoints.
for d,n in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 src='/scratch/node06/yashas.kotre/spec_decode/experiments/dflash_five_ba32_20260912/setup/'+d+'_pca.pt'
 dst='/tmp/yashas.kotre/spec_decode/experiments/dflash_decay32_20260912/setup/'
 print(c.ssh('scp '+shlex.quote(src)+' '+n+':'+dst))
subprocess.run(['scp',str(R/'stage_assets.py'),c.USER+'@turing.iiit.ac.in:'+stage+'/stage_assets.py'],check=True)
