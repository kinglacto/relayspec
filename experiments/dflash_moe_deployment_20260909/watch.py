"""Local state wait: the existing scheduler alone polls Slurm."""
from pathlib import Path
import time,json,sys
r=Path(__file__).resolve().parent
initial=int(sys.argv[1])
while True:
 p=r/'setup/full_done.json';done=json.loads(p.read_text()) if p.exists() else []
 log=(r/'setup/full_controller.log').read_text()
 if len(done)>initial or 'Traceback (most recent call last)' in log:
  print(log[-3000:],flush=True);break
 print('MONITOR',len(done),'of40 stages audited; scheduler active.',flush=True)
 time.sleep(60)
