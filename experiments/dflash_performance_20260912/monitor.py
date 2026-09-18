"""Sparse local collection while the priority baseline jobs finish."""
from pathlib import Path
import subprocess,time,sys,json
R=Path(__file__).resolve().parent
for _ in range(24):
 try:
  subprocess.run([sys.executable,str(R/'collect.py')],check=True,timeout=180)
  subprocess.run([sys.executable,str(R/'report.py')],check=True,timeout=60)
  if len(json.loads((R/'results/summary.json').read_text()))==6:
   print('ALL_BASELINE_ROWS_COLLECTED',flush=True);break
 except Exception as e:print(type(e).__name__,str(e),flush=True)
 time.sleep(900)
