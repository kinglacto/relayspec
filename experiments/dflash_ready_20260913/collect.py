from pathlib import Path
import sys,json,subprocess,shlex,tarfile,io,collections
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
jobs=[]
for name in ['gate_jobs.json','geometry_jobs.json','export_initial_jobs.json','second_probe_jobs.json','calibration_followup_jobs.json','calibrated_probe_jobs.json','gradient_analysis_jobs.json','extended_rank_jobs.json']:
 p=R/'setup'/name
 if p.exists():jobs+=json.loads(p.read_text())
ids=sorted({str(j.get('slurm_job_id',j.get('export_job',j.get('job')))) for j in jobs if j.get('slurm_job_id',j.get('export_job',j.get('job')))})
s=c.ssh('sacct -X -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
status={a[0]:{'state':a[1],'seconds':int(a[2])} for line in s.splitlines() if len(a:=line.split('|'))>=3 and a[0] in ids};(R/'setup/status.json').write_text(json.dumps(status,indent=2))
script='''from pathlib import Path
import tarfile,sys,io
files={}
for node in ['node08','node09']:
 r=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_ready_20260913'
 for folder in ['measurements','validation','results']:
  for p in (r/folder).glob('*.json'):
   rel=str(p.relative_to(r))
   if rel not in files or p.stat().st_mtime>files[rel].stat().st_mtime:files[rel]=p
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for rel,p in files.items():
  b=p.read_bytes();i=tarfile.TarInfo(rel);i.size=len(b);t.addfile(i,io.BytesIO(b))
'''
blob=subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','python3 -c '+shlex.quote(script)],timeout=90)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:t.extractall(R,filter='data')
print(collections.Counter(x['state'] for x in status.values()));c.reconcile()
