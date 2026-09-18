from pathlib import Path
import json,subprocess,sys,shlex,tarfile,io,collections
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
j=json.loads((R/'setup/jobs.json').read_text())+json.loads((R/'setup/client_jobs.json').read_text());ids=[x['slurm_job_id'] for x in j];raw=c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:dict(state=a[1],elapsed_seconds=int(a[2])) for l in raw.splitlines() if (a:=l.split('|'))[0] in ids};(R/'setup/status.json').write_text(json.dumps(states,indent=2))
s='''from pathlib import Path
import tarfile,sys,io
chosen={}
for node in ['node08','node09']:
 r=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_peak_deployment_20260912'
 for folder in ['measurements','validation','results']:
  for p in (r/folder).glob('*.json'):
   rel=str(p.relative_to(r))
   if rel not in chosen or p.stat().st_mtime>chosen[rel].stat().st_mtime:chosen[rel]=p
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for rel,p in chosen.items():
  b=p.read_bytes();i=tarfile.TarInfo(rel);i.size=len(b);t.addfile(i,io.BytesIO(b))
'''
b=subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','python3 -c '+shlex.quote(s)],timeout=90)
with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as t:t.extractall(R,filter='data')
print(collections.Counter(x['state'] for x in states.values()));c.reconcile()
