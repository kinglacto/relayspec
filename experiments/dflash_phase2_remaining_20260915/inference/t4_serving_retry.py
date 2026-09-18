"""Keep immutable training provenance; opt in to separately hashed T4 runtime fix."""
import subprocess,runpy,os,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base));old=subprocess.Popen
class PatchedPopen(old):
 def __init__(self,*args,**kwargs):
  env=kwargs.get('env')
  if env and env.get('CROSS_BRIDGE')=='1':
   env=dict(env);env['PYTHONPATH']=str(base/'inference/t4_bootstrap')+os.pathsep+env['PYTHONPATH'];kwargs['env']=env
  super().__init__(*args,**kwargs)
if '--preflight' not in sys.argv:
 import json,hashlib
 evidence=json.loads((base/'artifacts/T4/validation/bridge_repair.json').read_text())
 assert evidence['passed']
 for path,digest in evidence['source_sha'].items():
  assert hashlib.sha256((base/path).read_bytes()).hexdigest()==digest,'T4 bridge changed since validation'
subprocess.Popen=PatchedPopen
runpy.run_path(str(base/'serving.py'),run_name='__main__')
