"""Fetch final learned artifacts and records after the gated DAG completes."""
import json,time,subprocess,shlex,hashlib
from pathlib import Path
import control as c
R=c.R
while True:
 log=(R/'setup/architecture_pipeline.log').read_text()
 if 'Traceback' in log:raise RuntimeError('Pipeline failed; inspect before final collection')
 if 'CODING_ARCHITECTURES_COMPLETE_NEEDS_REPORT' in log and (R/'setup/maps_pipeline.log').exists() and 'CODING_MAPS_COMPLETE_NEEDS_REPORT' in (R/'setup/maps_pipeline.log').read_text():break
 time.sleep(60)
c.c.reconcile();j=c.access()
try:
 script="""from pathlib import Path
import json,hashlib
paths=[]
for folder in ['modules/full/draft_r3','modules/full/draft_r12','modules/full/fusion_r224','modules/full/fusion_full','modules/full/maps_full','validation']:
 paths.extend(p for p in Path(folder).rglob('*') if p.is_file() and p.name not in ['resume.pt','progress.json'])
paths.extend(Path('.').glob('*.py'))
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
Path('setup/architecture_artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\\n')
print(json.dumps(manifest))
"""
 manifest=json.loads(c.c.remote(script))
 names=[*manifest,'setup/architecture_artifact_manifest.json']
 cmd='cd '+shlex.quote(c.REMOTE)+' && tar -cf - '+shlex.join(names)
 proc=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote(cmd)],stdout=subprocess.PIPE)
 # Source files are already local; retain remote source snapshots separately.
 dest=R/'backup_architectures';dest.mkdir(exist_ok=True)
 subprocess.run(['tar','-xf','-','-C',str(dest)],stdin=proc.stdout,check=True);proc.wait();assert proc.returncode==0
 for name,digest in manifest.items():
  p=dest/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
  if not name.endswith('.py'):
   q=R/name;q.parent.mkdir(parents=True,exist_ok=True)
   if q.exists():
    if q.suffix=='.json':assert json.loads(q.read_text())==json.loads(p.read_text()),name
    else:assert q.read_bytes()==p.read_bytes(),name
   else:q.write_bytes(p.read_bytes())
 (R/'results').mkdir(exist_ok=True)
 (R/'results/architecture_checkpoint_backup.json').write_text(json.dumps({'passed':True,'files':len(manifest),'sha256':manifest,'source':c.REMOTE,'node':'node06'},indent=2)+'\n')
finally:c.c.ssh('scancel '+j)
c.c.reconcile()
subprocess.run(['python3',str(R/'report_architectures.py')],check=True)
c.c.state('coding_architectures_complete_report_ready_moe_held')
print('FINAL_REPORT_READY',flush=True)
