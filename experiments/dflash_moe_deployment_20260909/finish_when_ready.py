"""Finish artifacts automatically after all scheduled output audits succeed."""
from pathlib import Path
import json,subprocess,time
R=Path(__file__).resolve().parent
while True:
 p=R/'setup/full_done.json'
 if p.exists() and len(json.loads(p.read_text()))==len(json.loads((R/'setup/full_graph.json').read_text())):break
 log=(R/'setup/full_controller.log').read_text()
 if 'Traceback (most recent call last)' in log:raise RuntimeError('Controller needs investigation; no final report released')
 time.sleep(60)
for script in ['resource_audit.py','collect.py','backup.py','report.py']:
 subprocess.run(['python3',str(R/script)],check=True)
(R/'results/artifacts_ready.json').write_text(json.dumps({'complete':True,'manual_scientific_interpretation_pending':True},indent=2)+'\n')
print('FINAL_ARTIFACTS_READY',flush=True)
