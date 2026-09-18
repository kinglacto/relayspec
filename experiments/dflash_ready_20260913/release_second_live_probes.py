"""Release only completed, audited bounded interventions; failures remain held."""
from pathlib import Path
import json,math,hashlib,subprocess,sys
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
plan=json.loads((R/'setup/launch_plan.json').read_text());jobs=json.loads((R/'setup/gate_jobs.json').read_text())
groups=json.loads((R/'setup/second_probe_jobs.json').read_text())
if (R/'setup/calibrated_probe_jobs.json').exists():groups+=json.loads((R/'setup/calibrated_probe_jobs.json').read_text())
if (R/'setup/extended_rank_jobs.json').exists():groups+=json.loads((R/'setup/extended_rank_jobs.json').read_text())
for group in groups:
 if group['domain']=='kicad':continue # User cancelled remaining KiCad probes.
 for name in group['tasks']:
  task='probe_'+name;t=next(t for t in plan['tasks'] if t['id']==task)
  if any(j['task']==task and j['phase']=='full' for j in jobs):continue
  path=R/f"measurements/{group['domain']}_bfloat16_gate_{name}_part0.json"
  if not path.exists():continue
  x=json.loads(path.read_text());rows=x.get('methods',{}).get('probe',[])
  if not x.get('complete') or len(rows)!=2:continue
  assert all(math.isfinite(r['seconds']) and r['seconds']>0 and r['output_ids'] for r in rows)
  # Gate is full native/variant generation at domain cap. Original user waived agreement checks.
  minutes=30 if group['domain']!='kicad' else 180
  audit=dict(task=task,passed=True,command_sha256=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest(),gate_job=x['job_id'],rows=2,gate_seconds=sum(r['seconds'] for r in rows),intervention=name,review='Finite positive end-to-end timings; completed active-target nonthinking generation. Static algebra uses validated fold; dynamic radial/perpendicular hook uses actual input and frozen native fusion, with full/native overhead controls. No output-agreement or output-length validity test claimed.')
  p=R/f'validation/{task}.json';p.write_text(json.dumps(audit,indent=2));subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/'+group['node']+'/yashas.kotre/spec_decode/'+str(p.relative_to(root))],check=True)
  subprocess.run(['python3',str(R/'launch_gate.py'),task,'--node',group['node'],'--phase','full','--minutes',str(minutes)],check=True)
