from pathlib import Path
import json,datetime
import controller as c
R=Path(__file__).resolve().parent
jobs=json.loads((R/'setup/jobs.json').read_text());lookup={x['slurm_job_id']:x for x in jobs}
s=c.ssh('sacct -n -P -j '+','.join(lookup)+' --format=JobID,State,Start,End,ElapsedRaw,AllocTRES');events=[];records=[]
for line in s.splitlines():
 a=line.split('|')
 if a[0] not in lookup:continue
 j=lookup[a[0]];assert a[1]=='COMPLETED',(j,a)
 start=datetime.datetime.fromisoformat(a[2]);end=datetime.datetime.fromisoformat(a[3]);events += [(start,j['gpu_count']),(end,-j['gpu_count'])]
 records.append({'stage':j['stage'],'job_id':a[0],'state':a[1],'start':a[2],'end':a[3],'elapsed_seconds':int(a[4]),'gpus':j['gpu_count'],'allocation':a[5]})
assert len(records)==len(jobs)
active=peak=0
for t,delta in sorted(events,key=lambda x:(x[0],x[1])):active+=delta;peak=max(peak,active)
assert active==0 and peak<=4
fits=[x for x in records if x['stage'].startswith('fit_')]
evals=[x for x in records if '_full_' in x['stage']]
overlaps=[(a['stage'],b['stage']) for a in fits for b in evals if max(a['start'],b['start'])<min(a['end'],b['end'])]
assert not overlaps,overlaps
c.write(R/'results/resource_audit.json',{'passed':True,'peak_active_gpus':peak,'fit_timed_evaluation_overlaps':overlaps,'first_to_last_allocation_seconds':(max(t for t,d in events)-min(t for t,d in events)).total_seconds(),'actual_gpu_hours':sum(x['elapsed_seconds']*x['gpus']/3600 for x in records),'records':records})
print('PEAK_GPUS',peak)
