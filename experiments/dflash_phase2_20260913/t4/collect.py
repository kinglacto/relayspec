from pathlib import Path
import subprocess,json,tarfile
R=Path(__file__).resolve().parent
code='''from pathlib import Path
import tarfile
r=Path('/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913/t4');o=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/T4_results.tar.gz')
with tarfile.open(o,'w:gz') as t:
 for pattern in ['validation/**/*.json','validation/**/*.jsonl','preflight_fits/*/summary.json','preflight_fits/*/initialization.json','measurements/*.json','fits/*/summary.json','body_fits/*/summary.json','preflight_body/*/summary.json','preflight_cache/*json','initializer/summary.json','initializer/transfer.json']:
  for p in r.glob(pattern):
   if p.is_file():t.add(p,arcname=str(p.relative_to(r)))
'''
subprocess.run(['ssh','yashas.kotre@turing.iiit.ac.in','python3 -'],input=code,text=True,check=True)
subprocess.run(['scp','-q','yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/phase2_shared_audit/T4_results.tar.gz',str(R/'results.tar.gz')],check=True)
with tarfile.open(R/'results.tar.gz') as t:t.extractall(R/'results')
