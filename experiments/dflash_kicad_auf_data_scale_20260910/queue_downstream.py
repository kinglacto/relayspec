"""Finite capture/train/eval DAG; no work scales unless the bounded gates pass."""
from pathlib import Path
import json
import control as c
from queue_remaining import submit
R=Path(__file__).resolve().parent

def main():
 records=json.loads((R/'setup/jobs.json').read_text())
 gate=next(x['slurm_job_id'] for x in reversed(records) if x['stage']=='training_gate_complete')
 state=c.c.ssh('sacct -n -P -j '+gate+' --format=JobID,State')
 status=next(line.split('|')[1] for line in state.splitlines() if line.split('|')[0]==gate)
 assert status in ['RUNNING','PENDING','COMPLETED'],status
 c.sync()
 if status=='COMPLETED':
  lease=c.access()
  try:
   proof=json.loads(c.c.remote("import json\nfrom pathlib import Path\nprint(json.dumps({n:json.loads(Path('validation',n+'.json').read_text()) for n in ['features','training','tail']}))"))
   assert all(v['passed'] for v in proof.values());c.c.write(R/'validation/downstream_gate.json',proof)
  finally:c.c.ssh('scancel '+lease)
  captures=[c.c.submit('capture_full_'+str(w),gpus=1,minutes=120) for w in range(4)]
 else:captures=[submit('capture_full_'+str(w),1,120,[gate],'afterok') for w in range(4)]
 audit=submit('audit_full_features',0,20,captures,'afterok')
 train=submit('train_distinct',2,90,[audit],'afterok')
 evaluations=[submit('eval_distinct_'+str(w),1,90,[train],'afterok') for w in range(4)]
 finish=submit('finalize_distinct',0,15,evaluations,'afterok')
 c.c.write(R/'setup/downstream_handoff.json',{'capture':captures,'feature_audit':audit,'train':train,'evaluation':evaluations,'finalize':finish,'maximum_concurrent_gpus':4,'unique_examples':15366,'saved_counts':[4000,8000,12000,15366],'evaluated_counts':[8000,15366],'completion_marker':'results/COMPLETE.json'})
 c.sync()
 print(c.c.ssh('squeue -h -j '+','.join([*captures,audit,train,*evaluations,finish])+' -o "%i|%T|%R"'))
if __name__=='__main__':main()
