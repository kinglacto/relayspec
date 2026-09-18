"""Report all variants, preserve raw outputs, never infer accuracy from speculation."""
import json,math,random,hashlib
from pathlib import Path

def stats(path,count=128):
 rows=[json.loads(x) for x in path.read_text().splitlines()];assert len(rows)==count
 assert len({x['group_id'] for x in rows})==count and all(x['timing_valid'] for x in rows)
 return {'rows':rows,'seconds':sum(x['wall_seconds'] for x in rows),'tokens':sum(x['output_tokens'] for x in rows)}
def paired(control,test):
 a={x['group_id']:x for x in control['rows']};b={x['group_id']:x for x in test['rows']};assert a.keys()==b.keys()
 keys=sorted(a);rng=random.Random(42);ratios=[]
 for _ in range(2000):
  sample=[rng.choice(keys) for _ in keys];ratios.append(sum(a[k]['wall_seconds'] for k in sample)/sum(b[k]['wall_seconds'] for k in sample))
 ratios.sort()
 return {'wall_speedup':control['seconds']/test['seconds'],'throughput_speedup':(test['tokens']/test['seconds'])/(control['tokens']/control['seconds']),'paired_wall_ci95':[ratios[50],ratios[1949]],'exact_output_agreement':sum(a[k]['output_ids']==b[k]['output_ids'] for k in keys)}
def report(root):
 results={p.name.removesuffix('-r0.jsonl'):stats(p) for p in (root/'measurements/eval').glob('*-r0.jsonl')}
 assert len(results)==18
 control_provenance=[]
 old=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_rollout_length_20260905/evaluation2048')
 for mode in ('ar8','native8'):
  rows=[]
  for w in (0,1):
   p=old/('worker_'+str(w))/(mode+'-r0.jsonl');part=stats(p,64);rows+=part['rows']
   control_provenance.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
  assert len({x['group_id'] for x in rows})==128
  results[mode]={'rows':rows,'seconds':sum(x['wall_seconds'] for x in rows),'tokens':sum(x['output_tokens'] for x in rows)}
 table=[]
 for name,s in sorted(results.items()):
  base=results['ar4' if name in ('ar4','native4') else 'ar8'];row={'name':name,'tokens_per_second':s['tokens']/s['seconds'],'request_seconds':s['seconds'],**paired(base,s)}
  if name not in ['ar4','native4','ar8','native8']:row['versus_native8']=paired(results['native8'],s)
  table.append(row)
 out={'control_provenance':control_provenance,'rows':table,'limitations':['Custom interface objectives; eighteen predeclared configurations, final epoch3, no dev selection','Fixed sampled25% cached context positions; one training seed','128 previously inspected evaluation problems; exploratory','vLLM/L40S, not exact paper backend/hardware/timer','Timing comparisons across separate Slurm allocations; GPU identity recorded','BF16 output differences are reported; no task-accuracy equivalence claim'],'costs':[json.loads(p.read_text()) for p in (root/'modules').glob('*/summary.json')]}
 (root/'results').mkdir(exist_ok=True);(root/'results/summary.json').write_text(json.dumps(out,indent=2))
 lines=['| Variant | Speedup vs AR | Throughput vs AR |','|---|---:|---:|']+[f"| {x['name']} | {x['wall_speedup']:.3f}× | {x['throughput_speedup']:.3f}× |" for x in table]
 (root/'results/report.md').write_text('\n'.join(lines)+'\n\n'+'\n'.join(out['limitations'])+'\n')
if __name__=='__main__':
 import sys
 report(Path(sys.argv[1]))
