from pathlib import Path
import json,re,datetime
import controller as c
R=Path(__file__).resolve().parent;jobs=json.loads((R/'setup/jobs.json').read_text());known={j['slurm_job_id']:j for j in jobs};raw=c.ssh('sacct -n -P -j '+','.join(known)+' --format=JobID,State,ElapsedRaw,Start,End,AllocTRES,NodeList');records=[];events=[]
for line in raw.splitlines():
 a=line.split('|')
 if a[0] not in known:continue
 assert a[1].split()[0] in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY']
 m=re.search(r'gres/gpu=(\d+)',a[5]);g=int(m.group(1)) if m else 0;seconds=int(a[2]);records.append({**known[a[0]],'state':a[1],'seconds':seconds,'gpu_count_actual':g,'gpu_hours':seconds*g/3600,'start':a[3],'end':a[4],'node_actual':a[6]})
 if g and seconds:events.extend([(a[3],1,g),(a[4],0,-g)])
assert len(records)==len(known);live=peak=0
for _,_,delta in sorted(events):live+=delta;peak=max(peak,live)
assert live==0 and peak<=4
c.reconcile();b=json.loads((R.parents[1]/'turing_budget.json').read_text());assert not any(r.get('family')==R.name for r in b['active_reservations'])
span=(datetime.datetime.fromisoformat(max(r['end'] for r in records))-datetime.datetime.fromisoformat(min(r['start'] for r in records))).total_seconds()
x={'passed':True,'all_terminal':True,'records':records,'actual_gpu_hours':sum(r['gpu_hours'] for r in records),'peak_gpus':peak,'allocation_span_seconds':span,'scope':'GPU allocations include engine startup, warmup and validation; CPU-only source transfers are excluded; router CPU fitting is reported separately'};(R/'results/resources.json').write_text(json.dumps(x,indent=2)+'\n');print({k:v for k,v in x.items() if k!='records'})
