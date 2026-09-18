from pathlib import Path
import subprocess,json,time,sys
E=Path(__file__).resolve().parent;ROOT=E.parents[2];host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in';jobs=json.loads((E/'launches.json').read_text());ids=','.join(x['job_id'] for x in jobs)
while True:
 output=subprocess.check_output(['ssh',host,f'sacct -j {ids} -X -n -P -o JobID,State'],text=True)
 states=dict(line.split('|')[:2] for line in output.splitlines() if '|' in line)
 (E/'scheduler_status.json').write_text(json.dumps(states,indent=2))
 if any(s.startswith(('FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY')) for s in states.values()):
  print('ATTENTION',states,flush=True);break
 if len(states)==len(jobs) and all(s=='COMPLETED' for s in states.values()):
  subprocess.run([sys.executable,str(E/'collect.py')],check=True)
  subprocess.run([sys.executable,str(ROOT/'experiments/dflash_extensions_20260916/reconcile.py')],check=True)
  print('ALL_COMPLETE',flush=True);break
 time.sleep(45)
