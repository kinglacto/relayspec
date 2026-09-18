"""Release math baseline gates after adapter qualification, without fit dependencies."""
from pathlib import Path
import json, subprocess, sys

R = Path(__file__).resolve().parent
ready = R.parent / 'dflash_ready_20260913'
root = R.parents[1]
sys.path.insert(0, str(R.parent / 'dflash_auf_scaling_20260912'))
import controller as c

gate = json.loads((R / 'setup/math_gate.json').read_text())
assert gate['complete'] and len(gate['records']) == 16
assert all(x['adapter'].endswith('/gsm8k_sumit_seed0') for x in gate['records'])
path = ready / 'setup/launch_plan.json'
plan = json.loads(path.read_text())
ids = ['l40s_qwen8b_math_' + m for m in ['ar', 'native', 'eagle3', 'eagle_ar']]
for task in plan['tasks']:
    if task['id'] in ids:
        task['unresolved'] = []
path.write_text(json.dumps(plan, indent=2))
subprocess.run(['scp', str(path), c.USER + '@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/' + str(path.relative_to(root))], check=True)
jobs = json.loads((ready / 'setup/gate_jobs.json').read_text())
for task in ids:
    if not any(j['task'] == task for j in jobs):
        subprocess.run(['python3', str(ready / 'launch_gate.py'), task, '--node', 'node08', '--minutes', '20'], check=True)
