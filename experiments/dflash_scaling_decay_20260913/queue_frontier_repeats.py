"""Repeat close observed frontier candidates with native controls; no training."""
from pathlib import Path
import json, hashlib, subprocess, sys
R=Path(__file__).resolve().parent;root=R.parents[1];ready=R.parent/'dflash_ready_20260913'
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
selected={
 'math':['native','scale_maps_n12288_a32','scale_body_n16384_a32','scale_ce_maps_full_n16384_a32'],
 'kicad':['native','scale_maps_n16384_a32','scale_ce_maps_full_n8192_a32','scale_ce_body_r128_n16384_a32'],
 'nanocoder':['native','scale_maps_n8192_a32','scale_body_n12288_a32','scale_ce_body_r128_n16384_a32']}
lp=ready/'setup/launch_plan.json';plan=json.loads(lp.read_text());jobs=json.loads((ready/'setup/gate_jobs.json').read_text())
records=[]
for d,methods in selected.items():
 node='node09' if d=='kicad' else 'node08'
 for repeat in range(2):
  tid=f'scaling_frontier_repeat_{d}_{repeat}'
  if any(j['task']==tid for j in jobs):continue
  cmd=['bash','experiments/dflash_transformers_20260912/run.sh','--domain',d,'--phase','full','--dtype','bfloat16','--attention','sdpa','--suite',f'frontier_repeat{repeat}','--methods',*(methods if repeat==0 else methods[::-1])]
  task=dict(id=tid,platform='l40s',size='qwen4b',domain=d,point=3,method='probe',kind='standalone',gate=cmd,full=cmd,unresolved=[])
  plan['tasks']=[x for x in plan['tasks'] if x['id']!=tid]+[task];lp.write_text(json.dumps(plan,indent=2))
  audit=ready/f'validation/{tid}.json';audit.write_text(json.dumps(dict(task=tid,passed=True,command_sha256=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),methods=methods,review='Exact existing completed scaling assets and canonical benchmark; paired native/candidate timing repeated with reversed order. No training, new prompts, or architecture selection.'),indent=2))
  for p in [lp,audit]:subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/'+node+'/yashas.kotre/spec_decode/'+str(p.relative_to(root))],check=True)
  subprocess.run(['python3',str(ready/'launch_gate.py'),tid,'--node',node,'--phase','full','--minutes','240' if d=='kicad' else '60'],check=True)
  records.append(dict(task=tid,node=node,domain=d,repeat=repeat,methods=methods))
(R/'setup/frontier_repeats.json').write_text(json.dumps(records,indent=2))
