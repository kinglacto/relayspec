from pathlib import Path
import json,sys,hashlib,subprocess,math
R=Path(__file__).resolve().parent;ready=R.parent/'dflash_ready_20260913';root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
lp=ready/'setup/launch_plan.json';plan=json.loads(lp.read_text());jobs=json.loads((ready/'setup/gate_jobs.json').read_text())
for method in ['ar','native','eagle3','eagle_ar']:
 task='l40s_qwen8b_codealpaca_'+method;t=next(t for t in plan['tasks'] if t['id']==task)
 name=f'qwen8b_codealpaca_{method}_gate_part0.json' if method.startswith('eagle') else f'codealpaca_bfloat16_gate_l40s_qwen8b_{method}_part0.json';x=json.loads((ready/'measurements'/name).read_text());rows=x.get('rows') or x['methods'][method];assert x['complete'] and len(rows)==2 and all(math.isfinite(r['seconds']) and r['seconds']>0 for r in rows)
 p=ready/f'validation/{task}.json';p.write_text(json.dumps(dict(task=task,passed=True,command_sha256=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest(),gate_source=name,review='Active CodeAlpaca target; short and longer coding requests completed through canonical greedy nonthinking backend. User waived token agreement and output-length validity checks. EAGLE uses isolated Transformers4.53.3 plus pinned head-dimension compatibility patch; AR companion provided.'),indent=2));subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(p.relative_to(root))],check=True)
 if not any(j['task']==task and j['phase']=='full' for j in jobs):subprocess.run(['python3',str(ready/'launch_gate.py'),task,'--node','node08','--phase','full','--minutes','60' if method in ['ar','eagle_ar'] else '30'],check=True)
summary=json.loads((R/'modules/codealpaca/maps_full/summary.json').read_text());assert summary['optimizer_steps']==512 and summary['processed_examples']==4096
cfg=ready/'setup/qwen8b.json';x=json.loads(cfg.read_text());x['mapper_exports']['codealpaca']='experiments/dflash_qwen8b_20260913/exports/codealpaca/maps_full/model.safetensors';cfg.write_text(json.dumps(x,indent=2))
t=next(t for t in plan['tasks'] if t['id']=='l40s_qwen8b_codealpaca_mapped');t['unresolved']=[];lp.write_text(json.dumps(plan,indent=2))
for p in [cfg,lp]:subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(p.relative_to(root))],check=True)
if not any(j['task']==t['id'] for j in jobs):subprocess.run(['python3',str(ready/'launch_gate.py'),t['id'],'--node','node08','--minutes','20'],check=True)
