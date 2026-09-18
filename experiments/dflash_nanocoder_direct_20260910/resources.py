"""Local final Slurm/accounting inventory for this study only."""
import controller as c,json
from pathlib import Path
R=Path(__file__).resolve().parent
jobs=json.loads((R/'setup/jobs.json').read_text());c.reconcile();owned={x['slurm_job_id']:x for x in jobs}
raw=c.ssh('sacct -n -P -j '+','.join(owned)+' --format=JobID,State,ElapsedRaw,Start,End,NodeList')
records=[]
for line in raw.splitlines():
 a=line.split('|')
 if a[0] not in owned:continue
 rec={**owned[a[0]],'state':a[1],'seconds':int(a[2]),'start':a[3],'end':a[4],'nodes':a[5]};rec['gpu_hours']=rec['seconds']*rec['gpu_count']/3600;records.append(rec)
assert len(records)==len(jobs) and all(x['state'].split()[0] in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY'] for x in records)
result={'jobs':records,'total_allocated_gpu_hours':sum(x['gpu_hours'] for x in records),'training_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith(('train_batch','train_resume'))),'capture_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith('teacher_full')),'eval_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith('eval_')),'note':'Includes all study allocations, including bounded validation, model initialization and checkpoint export; optimization-only fit timers are reported separately.'}
c.write(R/'results/resources.json',result);print(json.dumps({k:v for k,v in result.items() if k!='jobs'},indent=2))
