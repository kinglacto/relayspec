import json,fcntl,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
with open(ROOT/'turing_budget.json.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'turing_budget.json';b=json.loads(p.read_text())
 active=[r for r in b['active_reservations'] if r.get('slurm_job_id')]
 if active:
  out=subprocess.check_output(['ssh',host,'sacct -X -j '+','.join(r['slurm_job_id'] for r in active)+' --format=JobIDRaw,State,ElapsedRaw -P -n'],text=True)
  for line in out.splitlines():
   job,state,sec=line.split('|')[:3]
   if state.split()[0] not in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']:continue
   for r in list(active):
    if r['slurm_job_id']!=job:continue
    assert not any(x.get('slurm_job_id')==job for x in b['usage_records'])
    charge=int(sec)*r['gpu_count']/3600;b['used']+=charge;b['usage_records'].append(dict(slurm_job_id=job,status=state,gpu_count=r['gpu_count'],elapsed_seconds=int(sec),charged_gpu_hours=charge));b['active_reservations'].remove(r)
 b['reserved_active']=sum(r['gpu_hours'] for r in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];p.write_text(json.dumps(b,indent=2)+'\n');print({k:b[k] for k in ['used','reserved_active','remaining']})
