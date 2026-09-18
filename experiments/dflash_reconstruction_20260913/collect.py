from common import *
import sys,subprocess
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
for d,n in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 remote=f'/scratch/{n}/yashas.kotre/spec_decode/experiments'
 for directory in [f'modules/{d}',f'paired/{d}']:
  dest=R/directory;dest.mkdir(parents=True,exist_ok=True)
  for name in ['summary.json','progress.json']:
   subprocess.run(['scp',c.USER+'@turing.iiit.ac.in:'+f'{remote}/{R.name}/{directory}/{name}',str(dest/name)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 (R/'measurements').mkdir(exist_ok=True)
 for w in range(8):
  name=f'{d}_bfloat16_full_reconstruction_32_part{w}.json'
  subprocess.run(['scp',c.USER+'@turing.iiit.ac.in:'+f'{remote}/dflash_ready_20260913/measurements/{name}',str(R/'measurements'/name)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
subprocess.run([sys.executable,str(R/'report.py')],check=True)
