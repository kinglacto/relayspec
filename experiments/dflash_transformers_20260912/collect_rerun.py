"""Collect current evaluation records only; no output equivalence/length validation."""
from pathlib import Path
import sys,json,subprocess,shlex,tarfile,io,datetime
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
jobs=json.loads((R/'setup/rerun_jobs.json').read_text());ids=[x['slurm_job_id'] for x in jobs]
raw=c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw,NodeList')
state={a[0]:dict(state=a[1],elapsed_seconds=int(a[2]),node=a[3]) for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
(R/'setup/rerun_status.json').write_text(json.dumps(dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=state),indent=2))
script='''import pathlib,tarfile,sys,io
roots=[pathlib.Path('/scratch/'+n+'/yashas.kotre/spec_decode/experiments/dflash_transformers_20260912') for n in ['node08','node09']]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for r in roots:
  for p in (r/'measurements').glob('*_full_rerun_*_part*.json'):
   blob=p.read_bytes();info=tarfile.TarInfo('measurements/'+p.name);info.size=len(blob);t.addfile(info,io.BytesIO(blob))
'''
blob=subprocess.check_output(['ssh','-o','ConnectTimeout=20',c.USER+'@turing.iiit.ac.in','python3 -c '+shlex.quote(script)],timeout=90)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:t.extractall(R,filter='data')
from collections import Counter
print(Counter(x['state'] for x in state.values()))
for d in ['math','nanocoder','kicad']:
 counts=Counter()
 for p in (R/'measurements').glob(d+'_*_full_rerun_*_part*.json'):
  for m,rows in json.loads(p.read_text())['methods'].items():counts[m]+=len(rows)
 print(d,dict(counts))
c.reconcile()
