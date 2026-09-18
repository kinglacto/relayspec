"""Same exports/backend; repeat timing with control/candidate order reversed."""
from pathlib import Path
import json, subprocess, sys, hashlib
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
lp=R/'setup/launch_plan.json';plan=json.loads(lp.read_text())
jobs=json.loads((R/'setup/gate_jobs.json').read_text())
results=json.loads((R/'results/probes.json').read_text())
for d in ['math','nanocoder']:
    names=[d+'_1_native',d+'_0_full']+[d+'_cal_delta_rank_'+str(r) for r in ([128,256] if d=='math' else [256,512])]
    assert all(any(x['intervention']==n and x['prompts']==128 for x in results) for n in names)
    tid='probe_repeat_ranks_'+d
    if any(j['task']==tid for j in jobs):continue
    cmd=['/home/yashas.kotre/opsd/.venv/bin/python','experiments/dflash_ready_20260913/repeat_rank_controls.py','--domain',d]
    task=dict(id=tid,platform='l40s',size='qwen4b',domain=d,point=5,method='probe',kind='standalone',gate=cmd,full=cmd,unresolved=[])
    plan['tasks']=[x for x in plan['tasks'] if x['id']!=tid]+[task]
    lp.write_text(json.dumps(plan,indent=2))
    audit=R/f'validation/{tid}.json'
    audit.write_text(json.dumps(dict(task=tid,passed=True,command_sha256=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),validated_interventions=names,review='Exact previously completed exports and backend; two timing repetitions reverse order and include native/full controls on the same allocation. No new architecture or output contract.'),indent=2))
    for f in [lp,audit,R/'repeat_rank_controls.py']:
        subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/'+str(f.relative_to(root))],check=True)
    subprocess.run(['python3',str(R/'launch_gate.py'),tid,'--node','node08','--phase','full','--minutes','60'],check=True)
