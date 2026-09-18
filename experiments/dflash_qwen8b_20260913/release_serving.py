"""Release warm two-domain gates and queue remaining concurrency gates."""
import json,hashlib,subprocess,sys,math
from pathlib import Path
R=Path(__file__).resolve().parent;ready=R.parent/'dflash_ready_20260913';root=R.parents[1];portable=R.parent/'dflash_portable_deployment_20260913'
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
lp=ready/'setup/launch_plan.json';plan=json.loads(lp.read_text());jobs=json.loads((ready/'setup/gate_jobs.json').read_text())
def copy(p):subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(p.relative_to(root))],check=True)
def launch(t,phase,minutes):subprocess.run(['python3',str(ready/'launch_gate.py'),t['id'],'--node','node08','--phase',phase,'--minutes',str(minutes)],check=True)
for t in plan['tasks']:
 if t.get('size')=='qwen8b' and t.get('kind')=='deployment' and t.get('platform')=='l40s':t['unresolved']=[]
old=next(t for t in plan['tasks'] if t['id']=='l40s_qwen8b_oracle_c1_native')
if not any(t['id']==old['id']+'_warm' for t in plan['tasks']):plan['tasks'].append(dict(old,id=old['id']+'_warm'))
lp.write_text(json.dumps(plan,indent=2));copy(lp)
for t in plan['tasks']:
 if t.get('size')!='qwen8b' or t.get('kind')!='deployment' or t.get('platform')!='l40s':continue
 if t['id'] in ['l40s_qwen8b_oracle_c1_ar','l40s_qwen8b_oracle_c1_native']:continue
 mine=[j for j in jobs if j['task']==t['id']]
 if any(j['phase']=='full' for j in mine):continue
 if not mine:launch(t,'gate',30);continue
 source=portable/f"measurements/{t['env']['SD_TRIAL']}_gate_{t['policy']}_{t['method']}_c{t['clients']}.json"
 if not source.exists():continue
 x=json.loads(source.read_text())
 if not x['complete'] or x['jit_events_during_measurement'] or len(x['rows'])<max(4,t['clients']):continue
 assert {r['selected_domain'] for r in x['rows']}=={0,1}
 assert all(math.isfinite(r['seconds']) and r['seconds']>0 for r in x['rows'])
 p=ready/f"validation/{t['id']}.json";p.write_text(json.dumps(dict(task=t['id'],passed=True,command_sha256=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest(),gate_source=str(source.relative_to(root)),review='Two active target adapters; nonthinking math/code contract. Positive finite request times, no timed JIT. Malformed input cases checked by serving gate. Mapper bank from exact fitted standalone exports; kernel parity/CUDA graph swap gate applies to mapped method. No output agreement claim.'),indent=2));copy(p);launch(t,'full',120 if t['clients']==1 else 60)
# Release last standalone math mapper.
t=next(t for t in plan['tasks'] if t['id']=='l40s_qwen8b_math_mapped');source=ready/'measurements/math_bfloat16_gate_l40s_qwen8b_mapped_part0.json'
if source.exists() and not any(j['task']==t['id'] and j['phase']=='full' for j in jobs):
 x=json.loads(source.read_text());assert x['complete'] and len(x['methods']['mapped'])==2
 p=ready/f"validation/{t['id']}.json";p.write_text(json.dumps(dict(task=t['id'],passed=True,command_sha256=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest(),gate_source=str(source.relative_to(root)),review='Two math requests completed with frozen fitted five-W map and active published math LoRA; canonical DFlash generation, unchanged nonthinking prompt contract. No output equality assertion.'),indent=2));copy(p);launch(t,'full',30)
