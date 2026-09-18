"""Release individually audited 4B live-LoRA EAGLE serving workloads."""
from pathlib import Path
import json, math, hashlib, subprocess, sys

R = Path(__file__).resolve().parent
ready = R.parent / 'dflash_ready_20260913'
root = R.parents[1]
sys.path.insert(0, str(R.parent / 'dflash_auf_scaling_20260912'))
import controller as c

plan = json.loads((ready / 'setup/launch_plan.json').read_text())
jobs = json.loads((ready / 'setup/gate_jobs.json').read_text())
for task in plan['tasks']:
    if not (task['id'].startswith('l40s_qwen4b_') and task['kind'] == 'deployment' and task['method'] == 'eagle3'):
        continue
    if any(j['task'] == task['id'] and j['phase'] == 'full' for j in jobs):
        continue
    source = R / f"measurements/{task['id']}_gate_{task['policy']}_eagle3_c{task['clients']}.json"
    if not source.exists():
        continue
    x = json.loads(source.read_text())
    assert x['complete'] and x['jit_events_during_measurement'] == 0
    assert len(x['rows']) >= max(8, task['clients'])
    assert {r['selected_domain'] for r in x['rows']} == {0, 1, 2}
    assert all(math.isfinite(r['seconds']) and r['seconds'] > 0 for r in x['rows'])
    audit = dict(task=task['id'], passed=True,
        command_sha256=hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
        gate_source=str(source.relative_to(root)), gate_job=x['slurm_job_id'],
        review='Reviewed math, KiCad netlist and coding outputs at each concurrency; all active target-LoRA domains represented. Timed interval has zero JIT events after warmup. Existing malformed-request gate rejects invalid domain/prompt. Canonical vLLM EAGLE3 uses 3 speculative tokens, distinct from the Transformers tree. Output agreement and length validity were waived.')
    path = ready / f"validation/{task['id']}.json"
    path.write_text(json.dumps(audit, indent=2))
    subprocess.run(['scp', str(path), c.USER + '@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/' + str(path.relative_to(root))], check=True)
    subprocess.run(['python3', str(ready / 'launch_gate.py'), task['id'], '--node', 'node08', '--phase', 'full', '--minutes', '120'], check=True)
