"""CPU-only aggregation and final report, after every evaluation job succeeds."""
from common import *
import subprocess,sys
jobs=json.loads((R/'setup/jobs.json').read_text());owned={x['slurm_job_id']:x for x in jobs if x['gpu_count']}
raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(owned),'--format=JobID,State,ElapsedRaw,Start,End,NodeList'],text=True);records=[]
for line in raw.splitlines():
 a=line.split('|')
 if a[0] not in owned:continue
 rec={**owned[a[0]],'state':a[1],'seconds':int(a[2]),'start':a[3],'end':a[4],'nodes':a[5]};rec['gpu_hours']=rec['seconds']*rec['gpu_count']/3600;records.append(rec)
assert len(records)==len(owned) and all(x['state'].split()[0] in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY'] for x in records)
put(R/'results/resources.json',{'jobs':records,'total_allocated_gpu_hours':sum(x['gpu_hours'] for x in records),'training_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith(('train_batch','train_resume'))),'capture_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith('teacher_full')),'eval_allocation_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith('eval_')),'note':'Allocation totals include setup and all bounded checks; fit timers are separate.'})
for script in ['collect.py','report.py']:subprocess.run([sys.executable,script],check=True)
put(R/'results/COMPLETE.json',{'complete':True,'report':'experiment_logs/2026-09-10_dflash_nanocoder_direct.md','exact_requests':1408,'speedup_table':'results/table.csv'})
