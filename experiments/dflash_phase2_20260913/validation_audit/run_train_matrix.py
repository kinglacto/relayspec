"""Allocation-bound preflight matrix. NEVER invokes full training."""
import json,subprocess,sys,os,time
from pathlib import Path
r=Path('/tmp/yashas.kotre/spec_decode');f=r/'experiments/dflash_phase2_20260913';pair=sys.argv[1]
manifest=json.loads((f/'setup/manifest.json').read_text());rows=[x for x in manifest['fits'] if x['pair']==pair and x['recipe']['examples']==4096]
if pair=='T3':rows=[x for x in rows if x['kind']!='body128']
results=[]
for x in rows:
 out=f/'validation_audit'/'training_logs'/(x['id']+'.txt');out.parent.mkdir(exist_ok=True)
 cmd=['/home/yashas.kotre/opsd/.venv/bin/torchrun','--standalone','--nproc_per_node=2',str(f/'train.py'),'--config',str(f/'validation_audit'/f'{pair}.json'),'--cell',x['id'],'--preflight']
 start=time.time()
 with out.open('w') as log:p=subprocess.run(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT)
 results.append({'cell':x['id'],'exit_code':p.returncode,'wall_seconds':time.time()-start,'log':str(out)})
 (f/'validation_audit'/f'{pair}_training_matrix.json').write_text(json.dumps(results,indent=2))
 print(json.dumps(results[-1]),flush=True)
 # Continue independent cells on failure, never certify failures.
