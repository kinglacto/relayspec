"""Fresh acceptance measurements; reuse trained checkpoint and frozen eval IDs."""
import json,sys
import sweep_r3 as s
sys.path.insert(0,str(s.R.parent))
from acceptance_metrics import aggregate
extra=f'''export PYTHONPATH={s.REMOTE}/setup/safe_draft_runtime:{s.REMOTE}
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT={s.REMOTE}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={s.REMOTE}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={s.REMOTE}/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT'''
def stages(tag,count,workers):
 return [s.shell(f'{tag}_{side}_{w}',f'python benchmark_safe_r3.py bench --tag full --results-tag {tag} --side {side} --count {count} --cap 2048 --worker {w} --workers {workers}',extra) for side in ['native','mapped'] for w in range(workers)]
def collect(tag,workers):
 result={}
 old=json.loads((s.R/'measurements/full/ar.json').read_text())['rows'];ref={x['group_id']:x['output_ids'] for x in old}
 for side in ['native','mapped']:
  parts=[s.fetch(f'measurements/{tag}/{side}'+('' if workers==1 else f'_part{w}')+'.json') for w in range(workers)]
  assert all(p['complete'] for p in parts)
  rows=[x for p in parts for x in p['rows']]
  assert len({x['group_id'] for x in rows})==len(rows)
  assert all(x['output_ids']==ref[x['group_id']] for x in rows),'Token mismatch: preserve outputs and stop'
  acceptance=aggregate(rows);assert acceptance and acceptance['verification_iterations']>0
  result[side]={'prompts':len(rows),'exact_vs_previous_ar':len(rows),'seconds':sum(x['seconds'] for x in rows),'tokens':sum(len(x['output_ids']) for x in rows),'acceptance':acceptance}
 return result
s.tasks(stages('acceptance_check_20260907',4,1))
r=collect('acceptance_check_20260907',1)
s.put(s.R/'validation/acceptance_counter_check.json',r)
print('COUNTERS_AND_EXACT_TOKENS_PASS',json.dumps(r),flush=True)
s.tasks(stages('acceptance128_20260907',128,2))
r=collect('acceptance128_20260907',2)
s.put(s.R/'results/acceptance128_20260907.json',r)
print('FINAL',json.dumps(r),flush=True)
