"""Audit NanoCoder diagnosis and scaling allocations after completion."""
from pathlib import Path
import json,datetime
import controller as c
R=Path(__file__).resolve().parent;lookup={}
for family in [R]:
 for job in json.loads((family/'setup/jobs.json').read_text()):lookup[job['slurm_job_id']]={**job,'family':family.name}
raw=c.ssh('sacct -n -P -j '+','.join(lookup)+' --format=JobID,State,Start,End,ElapsedRaw,AllocTRES,NodeList')
records=[];events=[]
for line in raw.splitlines():
 a=line.split('|')
 if a[0] not in lookup:continue
 j=lookup[a[0]];assert a[1].split()[0] in {'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'},a
 if int(a[4])==0:
  records.append({**j,'state':a[1],'start':None,'end':a[3],'elapsed_seconds':0,'allocation':a[5],'node':a[6]});continue
 start=datetime.datetime.fromisoformat(a[2]);end=datetime.datetime.fromisoformat(a[3]);assert a[6]=='node06'
 records.append({**j,'state':a[1],'start':a[2],'end':a[3],'elapsed_seconds':int(a[4]),'allocation':a[5],'node':a[6]})
 events.extend([(start,j['gpu_count']),(end,-j['gpu_count'])])
assert len(records)==len(lookup)
active=peak=0
for t,n in sorted(events,key=lambda x:(x[0],x[1])):active+=n;peak=max(peak,active)
assert active==0 and peak<=4
fits=[x for x in records if x['stage'].startswith('train_')]
evaluations=[x for x in records if x['stage'].startswith('eval_')]
overlaps=[(a['stage'],b['stage']) for a in fits for b in evaluations if max(a['start'],b['start'])<min(a['end'],b['end'])];assert not overlaps
c.reconcile()
result={'passed':True,'peak_active_gpus':peak,'training_timing_overlaps':overlaps,'allocation_span_seconds':(max(t for t,n in events)-min(t for t,n in events)).total_seconds(),'actual_gpu_hours':sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in records),'by_family':{f:sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in records if x['family']==f) for f in sorted({x['family'] for x in records})},'records':records}
(R/'results').mkdir(exist_ok=True);c.write(R/'results/resource_audit.json',result);print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
