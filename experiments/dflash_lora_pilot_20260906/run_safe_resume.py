"""Release the already trained pilot on the numerically checked vLLM runtime."""
import hashlib,json
import sweep_r3 as s

gate=json.loads((s.R/'validation/runtime_investigation_summary.json').read_text())
assert gate['full_evaluation_released']
assert gate['source_sha256']['benchmark_safe_r1.py']==hashlib.sha256((s.R/'benchmark_safe_r1.py').read_bytes()).hexdigest()
assert all(x['exact_matches']==x['total']==16 for x in gate['native_kernels_full_graphs'].values())
extra=f'''export PYTHONPATH={s.REMOTE}/setup/safe_draft_runtime:{s.REMOTE}
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT={s.REMOTE}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={s.REMOTE}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={s.REMOTE}/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT'''
stages=[]
for side,worker,workers in [('ar',0,2),('ar',1,2),('native',0,1),('mapped',0,1)]:
 stages.append(s.shell(f'safe_resume_{side}_{worker}',f'python benchmark_safe_r2.py bench --tag full --side {side} --count 128 --cap 2048 --worker {worker} --workers {workers}',extra))
s.c.state('full128_safe_runtime_evaluation')
try:
 s.tasks(stages)
 jid=s.access()
 try:
  s.c.remote('''from pathlib import Path
import json
root=Path('measurements/full')
parts=[json.loads((root/f'ar_part{i}.json').read_text()) for i in range(2)]
assert all(p['complete'] and len(p['rows'])==64 for p in parts)
rows=[x for p in parts for x in p['rows']]
by_id={x['group_id']:x for x in rows};assert len(by_id)==128
ids=[x['group_id'] for x in json.loads(Path('setup/math_eval.json').read_text())[:128]]
assert set(ids)==set(by_id)
result={k:v for k,v in parts[0].items() if k not in ('rows','worker','setup_and_warmup_seconds')}
result.update(rows=[by_id[i] for i in ids],setup_and_warmup_seconds=sum(p['setup_and_warmup_seconds'] for p in parts),merged_disjoint_workers=2)
(root/'ar.json').write_text(json.dumps(result,indent=2))
import math_report
''')
 finally:s.c.ssh('scancel '+jid)
 for side in ['ar','native','mapped']:s.fetch('measurements/full/'+side+'.json')
 s.fetch('results/math_summary.json')
 s.c.state('full128_complete_pending_manual_output_audit')
except Exception as exc:
 s.c.state('safe_full_stopped: '+repr(exc))
 raise
