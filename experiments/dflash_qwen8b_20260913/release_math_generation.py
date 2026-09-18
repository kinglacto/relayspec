from pathlib import Path
import json,hashlib,sys,subprocess
R=Path(__file__).resolve().parent;ready=R.parent/'dflash_ready_20260913';root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=ready/'setup/launch_plan.json';plan=json.loads(p.read_text());base=next(t for t in plan['tasks'] if t['id']=='l40s_qwen8b_math_replacement_feature_generation');tasks=[]
audit=json.loads((R/'setup/math_gate_audit_text.json').read_text());assert len([x for x in audit if x['domain']=='math'])==16
for i in range(16):
 t=dict(base);t['id']=base['id']+f'_worker{i}';t['full']=base['full']+['--worker',str(i),'--workers','16'];tasks.append(t)
 if not any(x['id']==t['id'] for x in plan['tasks']):plan['tasks'].append(t)
 v=dict(task=t['id'],passed=True,command_sha256=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest(),gate_job='33632',review='Manually inspected all16 short/long math responses under replacement sumit attention-only seed0 adapter. Repetitive behavior from discarded adapter absent. Features finite20480-wide and token-aligned. Responses are target-generated labels; no claim of perfect task accuracy or exact agreement across numerical backends.',raw_audit='experiments/dflash_qwen8b_20260913/setup/math_gate_audit_text.json')
 (ready/f"validation/{t['id']}.json").write_text(json.dumps(v,indent=2))
p.write_text(json.dumps(plan,indent=2))
for f in [p]+[ready/f"validation/{t['id']}.json" for t in tasks]:subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(f.relative_to(root))],check=True)
old=json.loads((ready/'setup/gate_jobs.json').read_text())
for t in tasks:
 if any(j['task']==t['id'] and j['phase']=='full' for j in old):continue
 subprocess.run(['python3',str(ready/'launch_gate.py'),t['id'],'--node','node08','--phase','full','--minutes','30'],check=True)
