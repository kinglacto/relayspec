"""Recompute primary RelaySpec pooled timings from immutable public raw snapshots."""
import json,hashlib,collections,statistics
from pathlib import Path
R=Path(__file__).resolve().parent;out=[]
for run in sorted((R/'primary').glob('bench-*')):
 groups=collections.defaultdict(dict);sources=[]
 for p in sorted(run.glob('*.jsonl')):
  sources.append({'file':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
  for line in p.open():
   r=json.loads(line);key=(r['problem_id'],r.get('turn_index',0),r.get('repetition',0))
   assert key not in groups[r['method']],(run,key)
   groups[r['method']][key]=r
 ar=groups['native_ar'];assert len(ar)==500
 native=groups.get('native_target_dflash',groups.get('native_target_eagle3',{}))
 for method,rs in groups.items():
  assert set(rs)==set(ar)
  n=sum(r['output_tokens'] for r in rs.values());sec=sum(r['request_seconds'] for r in rs.values());steps=[v for r in rs.values() for v in r.get('acceptance_lengths',[])]
  out.append({'run':run.name,'method':method,'requests':len(rs),'output_tokens':n,'request_seconds':sec,'pooled_request_tps':n/sec,'mean_request_tps':statistics.mean(r['output_tokens']/r['request_seconds'] for r in rs.values()),'pooled_decode_tps':n/sum(r['decode_seconds'] for r in rs.values()),'ar_exact_hashes':sum(r['output_hash']==ar[k]['output_hash'] for k,r in rs.items()),'over_2048':sum(r['output_tokens']>2048 for r in rs.values()),'mean_recorded_progress':statistics.mean(steps) if steps else None,'source_files':sources})
(R/'primary_metrics.json').write_text(json.dumps(out,indent=2)+'\n')
for r in out:print(r['run'],r['method'],round(r['pooled_request_tps'],4),'exact',r['ar_exact_hashes'],'over cap',r['over_2048'])
