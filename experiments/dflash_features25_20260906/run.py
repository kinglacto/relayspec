"""Monitor submitted capture jobs, reconcile GPU budget, retrieve retained manifest."""
import json,subprocess,shlex,time
from pathlib import Path
import controller as c
R=Path(__file__).resolve().parent
try:
 jobs=json.loads((R/'setup/jobs.json').read_text());ids=[x['slurm_job_id'] for x in jobs if x['stage'].startswith('capture')];assert len(ids)==2
 c.state('capturing_25_percent');c.wait(ids)
 cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=1','--mem=2G','--time=5','--job-name=sd-feature-manifest','--output=/dev/null','--wrap','sleep 280']
 jid=c.ssh(shlex.join(cmd)).strip().split(';')[0]
 try:
  for _ in range(60):
   if 'RUNNING' in c.ssh('squeue -h -j '+jid+' -o %T'):break
   time.sleep(2)
  else:raise RuntimeError('CPU manifest allocation queued')
  script="""from pathlib import Path
import json
r=Path('.');entries=[]
for split,count in [('train',128),('dev',2)]:
 for size in ['4','8']:
  paths=sorted((r/'features'/split/size).glob('*.meta.json'));assert len(paths)==count
  for p in paths:
   m=json.loads(p.read_text());f=p.with_suffix('').with_suffix('.pt');assert f.stat().st_size==m['bytes'];entries.append(dict(path=str(f),**m))
for split in ['train','dev']:
 a=[x for x in entries if x['path'].startswith('features/'+split+'/4/')];b=[x for x in entries if x['path'].startswith('features/'+split+'/8/')]
 assert all(x['positions']==y['positions'] and x['examples']==y['examples'] for x,y in zip(a,b))
out={'complete':True,'entries':entries,'total_bytes':sum(x['bytes'] for x in entries),'contract':json.loads((r/'setup/data_contract.json').read_text()),'retention':'Preserve sampled BF16 vectors, token positions, source rollouts and checksums. Node-local scratch; no durable backup implied.'}
(r/'manifest.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
"""
  out=json.loads(c.remote(script));c.write(R/'manifest.json',out)
 finally:c.ssh('scancel '+jid)
 c.reconcile();c.state('complete: paired 25% features retained')
 print('COMPLETE',out['total_bytes'],flush=True)
except Exception as e:c.state('stopped: '+repr(e));raise
