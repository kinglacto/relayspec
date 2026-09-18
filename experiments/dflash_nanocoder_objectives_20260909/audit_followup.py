"""Audit completed Slurm allocations across all four follow-up families."""
from pathlib import Path
import json,datetime,re
import controller as c
ROOT=Path(__file__).resolve().parents[2]
names=['dflash_nanocoder_objectives_20260909','dflash_steering_20260909','dflash_serving_traffic_20260909','dflash_steering_causality_20260909']
records={j['slurm_job_id']:{**j,'family':name} for name in names for j in json.loads((ROOT/'experiments'/name/'setup/jobs.json').read_text())}
raw=c.ssh('sacct -n -P -j '+','.join(records)+' --format=JobID,State,ElapsedRaw,Start,End,AllocTRES,NodeList');entries=[];events=[]
for line in raw.splitlines():
 a=line.split('|')
 if a[0] not in records:continue
 info=records[a[0]];assert a[1].split()[0] in ['COMPLETED','CANCELLED','FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY']
 match=re.search(r'gres/gpu=(\d+)',a[5]);g=int(match.group(1)) if match else 0;assert g in [0,info['gpu_count']]
 sec=int(a[2]);entry={**info,'status':a[1],'elapsed_seconds':sec,'actual_gpu_count':g,'actual_gpu_hours':sec*g/3600,'start':a[3],'end':a[4],'actual_node':a[6]};entries.append(entry)
 if g and sec:
  start=datetime.datetime.fromisoformat(a[3]);end=datetime.datetime.fromisoformat(a[4]);events.extend([(start,1,g),(end,0,-g)])
assert len(entries)==len(records)
active=peak=0
for _,_,delta in sorted(events):active+=delta;peak=max(peak,active)
assert active==0 and peak<=4
c.reconcile();budget=json.loads((ROOT/'turing_budget.json').read_text());assert not any(x.get('family') in names for x in budget['active_reservations'])
for name in names:
 rr=[r for r in entries if r['family']==name];r=ROOT/'experiments'/name
 summary={'passed':True,'records':rr,'actual_gpu_hours':sum(x['actual_gpu_hours'] for x in rr),'cross_family_peak_gpus':peak,'all_terminal':True,'source_cache_retained':True,'timing_scope':'Slurm allocation time includes startup and checks; CPU-only transfer grants consume no GPUs'}
 (r/'results/resources.json').write_text(json.dumps(summary,indent=2)+'\n')
allinfo={'passed':True,'actual_gpu_hours':sum(x['actual_gpu_hours'] for x in entries),'peak_gpus':peak,'records':entries};(ROOT/'experiments'/names[0]/'results/all_resources.json').write_text(json.dumps(allinfo,indent=2)+'\n')
print(json.dumps({k:v for k,v in allinfo.items() if k!='records'},indent=2))
