"""Manifest final artifacts and optionally reclaim disposable validation exports."""
from common import *
import control as s
import argparse

def main(cleanup):
    j=s.access()
    script='''from pathlib import Path
import json,hashlib
r=Path.cwd()
def record(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return {'path':str(p.relative_to(r)),'bytes':p.stat().st_size,'sha256':h.hexdigest()}
final=[]
for parent in ['exports','modules']:
 for tag in ['full','seed43','seed44']:
  root=r/parent/tag
  for p in sorted(root.rglob('*')):
   if p.is_file() and p.suffix in ['.pt','.safetensors']:final.append(record(p))
checks=[]
for tag in ['check','check_native','check_r2','check_r3']:
 root=r/'exports'/tag
 for p in sorted(root.glob('*/model.safetensors')):
  assert p.resolve().is_relative_to((r/'exports'/tag).resolve())
  checks.append(record(p))
result={'final_artifacts':final,'disposable_check_exports':checks,'final_artifact_bytes':sum(x['bytes'] for x in final),'check_export_bytes':sum(x['bytes'] for x in checks),'cleanup_requested':CLEANUP,'preserved':'All final checkpoints/factors, raw outputs, source, validation JSON, original rollouts and features'}
p=r/'results/artifact_manifest.json';p.write_text(json.dumps(result,indent=2)+'\\n')
if CLEANUP:
 for x in checks:(r/x['path']).unlink()
 result['deleted_check_weight_bytes']=sum(x['bytes'] for x in checks)
 p.write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''.replace('CLEANUP',repr(cleanup))
    try:result=json.loads(s.c.remote(script))
    finally:s.c.ssh('scancel '+j)
    put(R/'results/artifact_manifest.json',result)
    print({k:v for k,v in result.items() if k not in ['final_artifacts','disposable_check_exports']},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cleanup-checks',action='store_true');main(p.parse_args().cleanup_checks)
