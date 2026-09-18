"""Resumable fixed-LoRA experiment; stop on any failed stage or token mismatch."""
from launch import *
import time,subprocess,shlex

def fetch(paths):
 j=c.access()
 try:raw=c.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({p:json.loads(Path(p).read_text()) for p in '+repr(paths)+'}))')
 finally:c.c.ssh('scancel '+j)
 ds=json.loads(raw)
 for name,x in ds.items():
  p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
 return ds

def wait(ids,interval):
 while True:
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
  ss={x[0]:x[1] for line in raw.splitlines() if (x:=line.split('|'))[0] in ids}
  bad={k:v for k,v in ss.items() if v.split()[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']}
  if bad:c.c.reconcile();raise RuntimeError(bad)
  if len(ss)==len(ids) and all(v=='COMPLETED' for v in ss.values()):c.c.reconcile();return
  time.sleep(interval)

def run(stages,gpus,minutes,interval):
 existing={x['stage']:x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text())}
 ids=[existing[s] if s in existing else c.c.submit(s,gpus=gpus,minutes=minutes) for s in stages]
 c.c.state('running_'+stages[0]);wait(ids,interval)

def collect_eval(tag,count,workers,variants):
 paths=[f'measurements/{tag}_{v}/'+(('ar' if v=='ar' else 'native' if v=='native' else 'mapped')+(f'_part{i}' if workers>1 else '')+'.json') for v in variants for i in range(workers)]
 ds=fetch(paths);wanted=[x['group_id'] for x in json.loads((R/'setup/eval.json').read_text())[:count]];merged={}
 for v in variants:
  names=[p for p in paths if p.startswith(f'measurements/{tag}_{v}/')];rows=[]
  for name in names:assert ds[name]['complete'];rows+=ds[name]['rows']
  assert len(rows)==count and len({x['group_id'] for x in rows})==count
  lookup={x['group_id']:x for x in rows};assert set(lookup)==set(wanted);merged[v]=[lookup[k] for k in wanted]
 if 'ar' in merged:
  results={}
  for v,rows in merged.items():
   bad=[x['group_id'] for x,y in zip(rows,merged['ar']) if x['output_ids']!=y['output_ids'] or x['finish_reason']!=y['finish_reason']]
   results[v]={'exact':count-len(bad),'disagreements':bad}
  p=R/f'validation/{tag}_tokens.json';p.write_text(json.dumps(results,indent=2)+'\n');assert all(x['exact']==count for x in results.values())
 return merged

def main():
 gate=json.loads((R/'validation/manual_training_gate.json').read_text());assert gate['passed']
 groups={}
 for label,program,args in [('generate_full','generate_spec.py','--tag full --count 4096 --cap 4096'),('capture_full','capture.py','--tag full')]:
  groups[label]=[c.shell(f'{label}_{i}',('python bootstrap.py\n' if label=='generate_full' and i==0 else '')+f'python {program} {args} --worker {i} --workers 4',EXTRA) for i in range(4)]
 c.shell('train_full','python validate_collection.py --tag full --count 4096\ntorchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --epochs 3',EXTRA)
 c.shell('compress_full','python compress.py',EXTRA)
 variants=['ar','native','fusion_r56','fusion_svd2']
 groups['eval_probe']=[c.shell('eval_probe_'+v,f'python evaluate_r2.py --variant {v} --tag probe --count 8',EXTRA) for v in variants if v!='ar']
 for v in variants:groups['eval_'+v]=[c.shell(f'eval_full_{v}_{i}',f'python evaluate_r2.py --variant {v} --tag full --count 128 --worker {i} --workers 4',EXTRA) for i in range(4)]
 c.sync()
 run(groups['generate_full'],1,60,600)
 run(groups['capture_full'],1,45,150)
 run(['train_full'],2,30,240)
 fetch(['validation/collection_full.json','modules/full/fusion_r56/summary.json'])
 run(['compress_full'],1,10,60)
 fetch(['modules/full/fusion_svd2/summary.json'])
 run(groups['eval_ar'],1,120,900)
 refs=collect_eval('full',128,4,['ar'])['ar']
 run(groups['eval_probe'],1,30,120)
 probes=collect_eval('probe',8,1,[v for v in variants if v!='ar'])
 checks={v:{'exact':sum(x['output_ids']==y['output_ids'] and x['finish_reason']==y['finish_reason'] for x,y in zip(rows,refs[:8])),'reference':'first8 from full LoRA-target AR controls'} for v,rows in probes.items()}
 (R/'validation/probe_tokens.json').write_text(json.dumps(checks,indent=2)+'\n');assert all(x['exact']==8 for x in checks.values())
 for v in variants:
  if v!='ar':run(groups['eval_'+v],1,40,300)
 rows=collect_eval('full',128,4,variants)
 (R/'results').mkdir(exist_ok=True);(R/'results/rows.json').write_text(json.dumps(rows)+'\n')
 c.c.reconcile();c.c.state('all_128_complete_exact_pending_report')
 print('EXPERIMENT_MEASUREMENTS_COMPLETE',flush=True)
if __name__=='__main__':main()
