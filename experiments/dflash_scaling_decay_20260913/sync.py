from pathlib import Path
import tarfile,subprocess,sys,shlex,json
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
stage='/home/yashas.kotre/spec_decode/scaling_ce_stage_20260913'
c.ssh('mkdir -p '+stage)
up=R.parent/'dflash_lora_objective_20260907/upstream/SpecForge'
with tarfile.open(R/'setup/code.tar.gz','w:gz') as t:
 for p in [*R.glob('*.py'),*R.glob('*.sh'),*R.glob('*.md'),*(R/'setup').glob('*.json')]:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 for p in up.rglob('*.py'):
  if '.git' not in p.parts:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 t.add(up/'LICENSE',arcname=str((up/'LICENSE').relative_to(ROOT)))
subprocess.run(['scp',str(R/'setup/code.tar.gz'),c.USER+'@turing.iiit.ac.in:'+stage+'/code.tar.gz'],check=True)
for n in ['node08','node09']:print(n,c.ssh('ssh '+n+' '+shlex.quote('cd /tmp/yashas.kotre/spec_decode && tar xzf '+stage+'/code.tar.gz')))
for n in ['node08','node09']:
 cmd='cd /tmp/yashas.kotre/spec_decode/experiments/dflash_scaling_decay_20260913 && mkdir -p setup validation modules exports && ln -sfn ../dflash_decay32_20260912/features features && cp ../dflash_scaling_transformers_20260912/setup/*_[0-9]*.json setup/'
 print(c.ssh('ssh '+n+' '+shlex.quote(cmd)))
