"""Read-only scheduler monitor: one query every 15 minutes; exits on failure/completion."""
import json,time,collections,datetime
from pathlib import Path
import controller as c
R=Path(__file__).resolve().parent
jobs=json.loads((R/'setup/jobs.json').read_text());ids=','.join(x['slurm_job_id'] for x in jobs)
while True:
 try:
  raw=c.ssh('sacct -X -n -P -j '+ids+' --format=JobID,State,ElapsedRaw')
  states={x[0]:{'state':x[1],'elapsed':int(x[2])} for line in raw.splitlines() if (x:=line.split('|'))[0] in ids.split(',')}
  event={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'counts':dict(collections.Counter(x['state'] for x in states.values())),
   'running':[dict(job=x['slurm_job_id'],stage=x['stage'],**states[x['slurm_job_id']]) for x in jobs if states.get(x['slurm_job_id'],{}).get('state')=='RUNNING']}
  (R/'setup/monitor_latest.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
  if any(x['state'].split()[0] in {'FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED'} for x in states.values()):raise SystemExit('ATTENTION: terminal failure; inspect before continuing')
  if len(states)==len(jobs) and all(x['state']=='COMPLETED' for x in states.values()):break
 except (OSError,TimeoutError) as exc:print('Connection unavailable: '+str(exc),flush=True)
 time.sleep(900)
