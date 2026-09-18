from pathlib import Path
import sys,subprocess,shlex,tarfile,io,json,collections
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
jobs=json.loads((R/'setup/jobs.json').read_text());ids=[x['slurm_job_id'] for x in jobs]
raw=c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
state={a[0]:dict(state=a[1],elapsed_seconds=int(a[2])) for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
(R/'setup/status.json').write_text(json.dumps(state,indent=2))
script='''from pathlib import Path
import tarfile,sys,io
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for n in ['node08','node09']:
  root=Path('/scratch')/n/'yashas.kotre/spec_decode/experiments';r=root/'dflash_scaling_transformers_20260912'
  files=[*r.glob('modules/**/summary.json'),*r.glob('modules/**/progress.json'),*r.glob('setup/*_export.json'),*r.glob('validation/*.json')]
  for p in files:
   blob=p.read_bytes();info=tarfile.TarInfo(str(p.relative_to(r)));info.size=len(blob);t.addfile(info,io.BytesIO(blob))
  for p in (root/'dflash_transformers_20260912/measurements').glob('*_full_scaling_*_part*.json'):
   blob=p.read_bytes();info=tarfile.TarInfo('measurements/'+p.name);info.size=len(blob);t.addfile(info,io.BytesIO(blob))
'''
blob=subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','python3 -c '+shlex.quote(script)],timeout=90)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:t.extractall(R,filter='data')
print(collections.Counter(x['state'] for x in state.values()))
for d in ['math','kicad','nanocoder']:
 counts=collections.Counter()
 for p in (R/'measurements').glob(d+'_*json'):
  for method,rows in json.loads(p.read_text())['methods'].items():counts[method]+=len(rows)
 print(d,dict(counts))
c.reconcile()

try:
 data=c.ssh("cat /home/yashas.kotre/spec_decode/scaling_tf_stage_20260912/mapper_manifest.json");json.loads(data);(R/"setup/mapper_manifest.json").write_text(data)
except Exception as e:print("Mapper staging metadata pending",type(e).__name__)
