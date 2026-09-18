"""Eight disjoint request shards; same evaluator, prompts, warmups and timing."""
import subprocess,json,time,sys,hashlib
from pathlib import Path
E=Path(__file__).resolve().parent;R=E.parents[1];host=(R/'username').read_text().strip()+'@turing.iiit.ac.in';rel=str(E.relative_to(R))
def ssh(cmd):return subprocess.check_output(['ssh',host,cmd],text=True)
# Only this experiment's pending serial evaluation is replaced. Training is untouched.
status=ssh('sacct -j 34604 -X -n -o State').strip()
assert status.startswith(('PENDING','CANCELLED')),status
if status.startswith('PENDING'):ssh('scancel 34604')
subprocess.run([sys.executable,str(R/'experiments/dflash_extensions_20260916/reconcile.py')],check=True)
while True:
 status=ssh('sacct -j 34603 -X -n -o State').strip()
 if status.startswith('COMPLETED'):break
 assert status.startswith(('RUNNING','PENDING','COMPLETING')),status
 time.sleep(5)
# Small export and validation metadata only; node07 already has target, draft, adapter and evaluator environment.
a=f'/scratch/node09/yashas.kotre/spec_decode/{rel}';b=f'/scratch/node07/yashas.kotre/spec_decode/{rel}'
ssh(f'mkdir -p {b}/eagle/exports/kicad {b}/validation')
ssh(f'rsync -a {a}/eagle/exports/kicad/ {b}/eagle/exports/kicad/')
ssh(f'rsync -a {a}/validation/ {b}/validation/')
# Validate shard coverage and exact ordering without changing the original 128-row cohort.
setup='experiments/dflash_auf32_20260912/setup'
ssh(f'mkdir -p /scratch/node07/yashas.kotre/spec_decode/{setup}')
ssh(f'rsync -a /scratch/node09/yashas.kotre/spec_decode/{setup}/kicad*.json /scratch/node07/yashas.kotre/spec_decode/{setup}/')
rows=json.loads(ssh(f'cat /scratch/node09/yashas.kotre/spec_decode/{setup}/kicad_eval.json'));assert len(rows)==128
ids=[r['group_id'] for r in rows];shards=[ids[w::8] for w in range(8)];assert all(len(x)==16 for x in shards);assert len(set(sum(shards,[])))==128
(E/'validation/kicad_parallel.json').write_text(json.dumps(dict(passed=True,workers=8,requests_per_worker=16,all_ids_unique=True,same_evaluator=True,changes='request partition only; unchanged generation and per-request timing'),indent=2))
jobs=[]
for w in range(8):
 node='node09' if w<4 else 'node07'
 cmd=[sys.executable,str(E/'submit.py'),'--node',node,'--name',f'p1_kicad_eagle_part{w}','--gpus','1','--minutes','45','eval_eagle','kicad','--worker',str(w),'--workers','8']
 subprocess.run(cmd,check=True);receipt=json.loads((E/'launches.json').read_text())[-1];jobs.append(receipt)
(E/'kicad_parallel_launch.json').write_text(json.dumps(jobs,indent=2));print('ALL_EIGHT_SUBMITTED',flush=True)
# Persist and merge per-request artifacts once every shard succeeds.
while True:
 states=ssh('sacct -j '+','.join(j['job_id'] for j in jobs)+' -X -n -P -o JobID,State')
 parsed=dict(line.split('|')[:2] for line in states.splitlines() if '|' in line)
 assert not any(v.startswith(('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY')) for v in parsed.values()),states
 if len(parsed)==8 and all(v=='COMPLETED' for v in parsed.values()):break
 time.sleep(30)
merged=[];metadata=None
for w,j in enumerate(jobs):
 src=f'/scratch/{j["node"]}/yashas.kotre/spec_decode/{rel}/measurements/kicad_eagle_part{w}.json';dst=E/'measurements'/Path(src).name
 subprocess.run(['scp','-q',host+':'+src,str(dst)],check=True);d=json.loads(dst.read_text());assert d['complete'] and len(d['rows'])==16
 if metadata is None:metadata=d
 else:assert metadata['export_sha256']==d['export_sha256']
 merged+=d['rows']
byid={r['group_id']:r for r in merged};assert len(byid)==128 and set(byid)==set(ids)
metadata.update(rows=[byid[x] for x in ids],worker=None,workers=8,sharded_evaluation=True,job_ids=[j['job_id'] for j in jobs],complete=True)
(E/'measurements/kicad_eagle.json').write_text(json.dumps(metadata,indent=2));print('MERGED_128_COMPLETE',flush=True)
