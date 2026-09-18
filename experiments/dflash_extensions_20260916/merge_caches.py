"""Local coordinator: copy only immutable completed shards, then verify complete ID set."""
import json,subprocess,time,shlex
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent;host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in';rel=str(E.relative_to(ROOT))
def remote(args):return subprocess.check_output(['ssh',host,shlex.join(args)],text=True)
while True:
 jobs=json.loads((E/'parallel_launch.json').read_text())
 if len(jobs)==6:break
 time.sleep(10)
ids=','.join(x['job_id'] for x in jobs)
while True:
 states=remote(['sacct','-X','-j',ids,'--format=JobIDRaw,State','-P','-n']);status={line.split('|')[0]:line.split('|')[1] for line in states.splitlines() if line}
 if any(s.split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for s in status.values()):raise RuntimeError(status)
 for node in ['node09','node07']:
  src=f'/scratch/{node}/yashas.kotre/spec_decode/{rel}/cache/eagle/'
  dst=f'/scratch/node08/yashas.kotre/spec_decode/{rel}/cache/eagle/'
  remote(['bash','-c','if test -d '+shlex.quote(src)+'; then '+shlex.join(['rsync','-a','--ignore-existing','--include=*.pt','--exclude=*',src,dst])+'; fi'])
 if len(status)==6 and all(s=='COMPLETED' for s in status.values()):break
 time.sleep(30)
code="""import json,pathlib,hashlib
root=pathlib.Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_extensions_20260916')
rows=json.loads(pathlib.Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json').read_text())['rows'][:16384]
missing=[r['id'] for r in rows if not(root/'cache/eagle'/(hashlib.sha256(json.dumps(r['id'],sort_keys=True,separators=(',',':')).encode()).hexdigest()+'.pt')).exists()]
assert not missing,len(missing)
(root/'cache_merged.json').write_text(json.dumps({'complete':True,'records':16384,'source_nodes':['node08','node09','node07']}))
"""
remote(['python3','-c',code]);print('All 16384 EAGLE cache records merged',flush=True)
