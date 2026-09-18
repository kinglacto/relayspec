"""Stage fixed 8B workloads; queue first live-LoRA AR/native/EAGLE gates."""
from pathlib import Path
import json, subprocess, shlex, sys
R=Path(__file__).resolve().parent;root=R.parents[1]
ready=R.parent/'dflash_ready_20260913';portable=R.parent/'dflash_portable_deployment_20260913'
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
base='/scratch/node08/yashas.kotre/spec_decode/'
files=list((R/'router/serving').rglob('*.json'))+list((R/'router/serving').rglob('*.npz'))
files += list(portable.glob('*.py'))+[portable/'run.sh',portable/'setup/runtime/sitecustomize.py',R/'prepare_serving_bank.py']
for directory in sorted({str(p.parent.relative_to(root)) for p in files}):
    c.ssh('mkdir -p '+shlex.quote(base+directory))
for path in files:
    subprocess.run(['scp',str(path),c.USER+'@turing.iiit.ac.in:'+base+str(path.relative_to(root))],check=True)
lp=ready/'setup/launch_plan.json';plan=json.loads(lp.read_text())
first=[]
for task in plan['tasks']:
    if task.get('platform')=='l40s' and task.get('size')=='qwen8b' and task.get('kind')=='deployment':
        task['env']['SD_DATA_ROOT']='/tmp/yashas.kotre/spec_decode/experiments/dflash_qwen8b_20260913/router/serving'
        task['env']['SD_BATCH_BANK']='experiments/dflash_qwen8b_20260913/router/serving/qwen8b_bank.pt'
        if task['method'] in ['ar','native','eagle3']:
            task['unresolved']=[]
            if task['policy']=='oracle' and task['clients']==1:first.append(task['id'])
lp.write_text(json.dumps(plan,indent=2))
subprocess.run(['scp',str(lp),c.USER+'@turing.iiit.ac.in:'+base+str(lp.relative_to(root))],check=True)
jobs=json.loads((ready/'setup/gate_jobs.json').read_text())
for task in first:
    if not any(j['task']==task for j in jobs):
        subprocess.run(['python3',str(ready/'launch_gate.py'),task,'--node','node08','--minutes','30'],check=True)
