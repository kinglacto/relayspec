from pathlib import Path
import json,hashlib,math,subprocess,sys
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
path=R/'setup/launch_plan.json';plan=json.loads(path.read_text());release=[]
for t in list(plan['tasks']):
 if not t['id'].startswith('probe_kicad_') or '_shard' in t['id']:continue
 name=t['id'][6:];p=R/f'measurements/kicad_bfloat16_gate_{name}_part0.json'
 if not p.exists():continue
 x=json.loads(p.read_text());assert x['complete'] and len(x['methods']['probe'])==2 and all(math.isfinite(v['seconds']) and v['seconds']>0 for v in x['methods']['probe'])
 splits=8 if 'whole_rank' in t['id'] else 1
 for worker in range(splits):
  q=dict(t)
  if splits>1:
   q['id']=t['id']+f'_shard{worker}';q['full']=t['full']+['--worker',str(worker),'--workers',str(splits)]
   if not any(v['id']==q['id'] for v in plan['tasks']):plan['tasks'].append(q)
  audit={'task':q['id'],'passed':True,'command_sha256':hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest(),'gate_job':x['job_id'],'rows':2,'note':'Reuse the identical intervention gate; full workload partitioned by original prompt index to bound runtime.'}
  (R/f"validation/{q['id']}.json").write_text(json.dumps(audit,indent=2));release.append((q['id'],90 if splits>1 else 120))
path.write_text(json.dumps(plan,indent=2))
subprocess.run(['scp',str(path),c.USER+'@turing.iiit.ac.in:/scratch/node09/yashas.kotre/spec_decode/'+str(path.relative_to(ROOT))],check=True)
old=json.loads((R/'setup/gate_jobs.json').read_text())
for task,minutes in release:
 if any(j['task']==task and j['phase']=='full' for j in old):continue
 p=R/f'validation/{task}.json';subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/node09/yashas.kotre/spec_decode/'+str(p.relative_to(ROOT))],check=True)
 subprocess.run(['python3',str(R/'launch_gate.py'),task,'--node','node09','--phase','full','--minutes',str(minutes)],check=True)
