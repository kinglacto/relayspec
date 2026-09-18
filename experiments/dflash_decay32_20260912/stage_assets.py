"""Master-side staging of existing feature caches; release only this family's jobs."""
from pathlib import Path
import subprocess,shlex,json,time,os
SRC=Path('/scratch/node06/yashas.kotre/spec_decode');DST='/tmp/yashas.kotre/spec_decode';R=Path('/home/yashas.kotre/spec_decode/decay32_stage_20260912')
def resolve(p):
 for _ in range(15):
  for i in range(1,len(p.parts)+1):
   x=Path(*p.parts[:i])
   if x.is_symlink():
    t=x.readlink();t=t if t.is_absolute() else x.parent/t;p=Path(str(t).replace(DST,str(SRC),1)).joinpath(*p.parts[i:]);break
  else:return p
 raise RuntimeError(str(p))
def ssh(n,s):return subprocess.check_output(['ssh',n,s],text=True)
records=[]
for d,n in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 start=time.monotonic();src=resolve(SRC/'experiments/dflash_auf32_20260912/features'/d)
 fs=sorted(src.glob('*.pt'));assert len(fs)==128
 dest=DST+'/experiments/dflash_decay32_20260912/features/'+d
 ssh(n,'mkdir -p '+shlex.quote(dest))
 subprocess.run(['rsync','-a','--partial',str(src)+'/',n+':'+dest+'/'],check=True)
 # Verify transfer inventory; rsync also checks reconstructed transfer data.
 expected={p.name:p.stat().st_size for p in fs}
 actual=json.loads(ssh(n,'python3 -c '+shlex.quote('import json,pathlib;print(json.dumps({p.name:p.stat().st_size for p in pathlib.Path('+repr(dest)+').glob("*.pt")}))')))
 assert expected==actual
 first=fs[0].name
 script='''from pathlib import Path
import json
r=Path(ROOT);p=r/'features'/CHECK;p.mkdir(parents=True,exist_ok=True)
f=p/FIRST
if not f.exists():f.symlink_to(r/'features'/DOMAIN/FIRST)
'''.replace('ROOT',repr(DST+'/experiments/dflash_decay32_20260912')).replace('CHECK',repr('check_'+d)).replace('FIRST',repr(first)).replace('DOMAIN',repr(d))
 ssh(n,'python3 -c '+shlex.quote(script))
 records.append(dict(domain=d,node=n,source=str(src),files=expected,bytes=sum(expected.values()),seconds=time.monotonic()-start))
 (R/'transfer_status.json').write_text(json.dumps(records,indent=2))
 # Jobs are already queued. Data readiness is the only reason for the hold.
 jobs=json.loads((R/'jobs.json').read_text());ids=[j['slurm_job_id'] for j in jobs if j['domain']==d and j['stage']=='preflight']
 subprocess.run(['scontrol','release',','.join(ids)],check=True)
 print('READY_RELEASED',d,n,ids,flush=True)
print('ALL_READY',flush=True)
