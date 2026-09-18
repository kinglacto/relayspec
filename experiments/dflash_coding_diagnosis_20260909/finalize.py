"""Record code provenance, mirror derived artifacts, verify remote copies."""
from pathlib import Path
import json,hashlib,subprocess,shlex
import control as c
R=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(p for p in R.glob('*.py'))
dependencies=[R.parents[1]/'experiments/dflash_lora_pilot_20260906/capture_runtime.py',R.parents[1]/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py',R.parents[1]/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py']
if 'fusion_interpretability' in R.name:dependencies += [R.parent/'dflash_coding_diagnosis_20260909'/n for n in ['capture.py','common.py','probe_model.py','summarize.py']]
manifest={p.name:sha(p) for p in files}
for p in dependencies:
 assert p.exists(),p
 manifest[str(p.relative_to(R.parents[1]))]=sha(p)
(R/'setup/source_manifest.json').write_text(json.dumps(manifest,indent=2))
(R/'FILES.txt').write_text('\n'.join(sorted(set(str(p.relative_to(R)) for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts)|{'FILES.txt','results/remote_verification.json'}))+'\n')
c.sync();j=c.access()
try:
 names=['results','FILES.txt'];tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*names],stdout=subprocess.PIPE)
 subprocess.run(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cd '+c.REMOTE+' && tar -xf -')],stdin=tar.stdout,check=True);tar.stdout.close();assert tar.wait()==0
 expected={str(p.relative_to(R)):sha(p) for p in R.glob('results/*') if p.is_file() and p.name!='remote_verification.json'}
 script='''from pathlib import Path
import hashlib,json
expected='''+repr(expected)+'''
actual={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in expected}
assert actual==expected
print(json.dumps({'passed':True,'files':actual,'node':'node06'}))
'''
 result=json.loads(c.c.remote(script));(R/'results/remote_verification.json').write_text(json.dumps(result,indent=2));print('Verified',len(expected),'result artifacts',R.name)
finally:c.c.ssh('scancel '+j)
