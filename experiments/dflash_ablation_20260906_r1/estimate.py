"""Measured staged budget; refuses to turn missing H/runtime costs into false precision."""
import json,argparse,statistics
from pathlib import Path
from specs import initial,LENGTHS,ModuleSpec

def estimate(root):
 fits=[json.loads(x.read_text()) for x in root.glob('modules/*/summary.json')]
 benches=[json.loads(x.read_text()) for x in root.glob('measurements/runtime/*.summary.json')]
 rates={}
 for d in fits:
  s=d['spec'];k=s['interface']+'_'+s['fusion']+'_'+s['order']
  duration=sum(e['wall_seconds'] for e in d['history'])
  rates[k]=duration/(d['positions_per_epoch']*len(d['history']))
 # Precise source length/count calculation uses retained rollout IDs only, never feature reads.
 from data import rows
 from sampling import positions
 positions_by={}
 for length in LENGTHS:
  n=0
  for i,row in enumerate(rows('train',16384),1):
   p=positions(len(row['full_ids']),len(row['prompt_token_ids']),row['group_id']);n+=sum(x<len(row['prompt_token_ids'])+length for x in p)
   if i in (1024,4096,8192,16384):positions_by[f'{length}:{i}']=n
 modules={m.id:m for v in initial() for m in v.modules()};cost=0;missing=[]
 for m in modules.values():
  k=m.interface+'_'+m.fusion+'_'+m.order
  if k not in rates:missing.append(k);continue
  positions=m.size*30 if m.interface=='H' else positions_by[f'{m.length}:{m.size}']
  cost+=3*positions*rates[k]
 benchmark_seconds=statistics.median([d['measurement_wall_seconds']/d['args']['count'] for d in benches]) if benches else None
 return {'initial_module_fits':len(modules),'initial_fit_gpu_hours_extrapolated':cost/3600,'missing_cost_classes':sorted(set(missing)),'position_counts':positions_by,'probe_request_seconds':benchmark_seconds,'full_runtime_eta':None,'reason':'Head capture, validation, cold starts and adaptive size-stage fit costs must be included; 64-token probe timing cannot reliably predict 2048-token evaluation. Report range after representative cost measurements.','adapted_variants':112,'max_parallel_gpus':2}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(estimate(a.root),indent=2))
