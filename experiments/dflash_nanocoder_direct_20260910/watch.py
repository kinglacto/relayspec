"""Sparse monitoring and automatic phase transition, within the four-GPU cap."""
import time,subprocess,json
import control as c

def states(ids):
 c.c.reconcile();raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
 return {a[0]:{'state':a[1],'seconds':int(a[2])} for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}

def wait_phase(ids,seconds,name):
 while True:
  time.sleep(seconds);s=states(ids);print(name,s,flush=True)
  bad={k:v for k,v in s.items() if v['state'].split()[0] not in ['RUNNING','PENDING','COMPLETING','COMPLETED']}
  if bad:raise RuntimeError('Inspect before resuming '+str(bad))
  if len(s)==len(ids) and all(v['state']=='COMPLETED' for v in s.values()):return
  if name=='TRAIN':
   print(c.c.remote("from pathlib import Path\nimport json\nfor p in sorted(Path('modules').glob('*/progress.json')):\n if p.parent.name.startswith(('linear56_','full_','mlp56_')):\n  q=p.parent/'summary.json';x=json.loads((q if q.exists() else p).read_text());print(p.parent.name,'complete' if q.exists() else x['step'],round(x['seconds'],1))"),flush=True)

wait_phase(['30645','30646'],900,'TRAIN')
c.sync()
j=c.access()
try:
 print(c.c.remote("import json\nfrom pathlib import Path\nfor a in ['linear56','full','mlp56']:\n for o in ['ce','mse','ce_mse']:\n  p=Path('modules')/(a+'_'+o)/'summary.json';x=json.loads(p.read_text());assert x['steps']==6759 and x['count']==18019 and x['labels_seen']==15782823\nprint('ALL_NINE_FITS_COMPLETE')"))
finally:c.c.ssh('scancel '+j)
ids=[c.c.submit('eval_'+str(w),gpus=1,minutes=60) for w in range(4)]
wait_phase(ids,300,'EVAL')
# Fetch compact evidence and final factors; optimizer resumes remain persisted remotely.
subprocess.run(['python3','fetch.py','measurements','results','validation','modules'],check=True)
subprocess.run(['python3','collect.py'],check=True)
subprocess.run(['python3','resources.py'],check=True)
print('BENCHMARK_COMPLETE_READY_FOR_REVIEW',flush=True)
