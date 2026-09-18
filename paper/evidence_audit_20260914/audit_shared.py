"""Read only explicitly shared metadata; never open weights or private-home symlinks."""
import subprocess,json,base64,hashlib,pathlib
out=pathlib.Path(__file__).parent
user=pathlib.Path('username').read_text().strip()
remote=r'''
import json,base64,hashlib,pathlib
root=pathlib.Path('/scratch/node07/aryama.murthy')
files=[]
for name in ['n16384-llama-dense','refine-cross-long']:
 for f in ['history.jsonl','COMPLETE.json']:files.append(root/f'family-scale-20260907/fits/{name}/{f}')
for rel in ['transfer-reproduction-20260907/full-package/src/train.py','transfer-reproduction-20260907/full-package/src/mapper.py','transfer-reproduction-20260907/full-package/src/metrics.py','transfer-reproduction-20260907/full-package/src/sampling.py','transfer-reproduction-20260907/full-package/pins.json','transfer-reproduction-20260907/work/full_run_contract.json','transfer-reproduction-20260907/work/results/full16384-final.json','family-scale-20260907/fits/n16384-llama-dense/trial.json','family-scale-20260907/fits/refine-cross-long/trial.json','family-scale-20260907/selection/final/selection.json','family-eval128-20260908/wave0/lane2/shared/mapper-campaign.json']:
 files.append(root/rel)
for w in range(16):
 for lane in range(4): files.append(root/f'family-eval128-20260908/wave{w}/lane{lane}/shared/benchmark-rank0.jsonl')
p=root/'transfer-reproduction-20260907/work/results/full16384-final.json'
x=json.loads(p.read_text())
def walk(x):
 if isinstance(x,dict):
  for v in x.values():walk(v)
 elif isinstance(x,list):
  for v in x:walk(v)
 elif isinstance(x,str) and x.startswith('/scratch/aryama.murthy/') and x.endswith('.jsonl'):files.append(root/x.removeprefix('/scratch/aryama.murthy/'))
walk(x)
for p in dict.fromkeys(files):
 if not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
  print(json.dumps({'source':str(p),'unavailable':True}));continue
 b=p.read_bytes()
 print(json.dumps({'source':str(p),'relative':str(p.relative_to(root)),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'content':base64.b64encode(b).decode()}))
'''
r=subprocess.run(['ssh',user+'@turing.iiit.ac.in','python3 -'],input=remote,text=True,capture_output=True,check=True)
manifest=[]
for line in r.stdout.splitlines():
 x=json.loads(line);b=x.pop('content',None)
 if b is not None:
  p=out/'shared'/x['relative'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(base64.b64decode(b));x['snapshot']=str(p)
 manifest.append(x)
(out/'shared_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('snapshots',len(manifest),'bytes',sum(x.get('bytes',0) for x in manifest),'unavailable',sum(x.get('unavailable',False) for x in manifest))
