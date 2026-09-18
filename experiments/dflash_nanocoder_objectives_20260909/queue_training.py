"""Queue the remaining authorized fits, respecting shared reservations."""
from pathlib import Path
import subprocess,json,time,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent));import controller as c
jobs=[('dflash_nanocoder_objectives_20260909','train_auf',120),('dflash_steering_20260909','train_kicad',45)]
jobs=[j for j in jobs if not any(x['stage']==j[1] for x in json.loads((ROOT/'experiments'/j[0]/'setup/jobs.json').read_text()))]
while jobs:
 c.reconcile();budget=json.loads((ROOT/'turing_budget.json').read_text())
 if sum(x['gpu_count'] for x in budget['active_reservations'])<=2:
  family,stage,minutes=jobs[0]
  records=json.loads((ROOT/'experiments'/family/'setup/jobs.json').read_text())
  if not any(x['stage']==stage for x in records):
   code='import controller as c;c.submit('+repr(stage)+',gpus=2,minutes='+str(minutes)+')'
   subprocess.run(['python3','-c',code],cwd=ROOT/'experiments'/family,check=True)
  jobs.pop(0)
 if jobs:time.sleep(600)
print('ALL_TRAINING_SUBMITTED',flush=True)
