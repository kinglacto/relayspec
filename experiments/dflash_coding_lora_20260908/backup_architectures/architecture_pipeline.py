"""Four-GPU DAG; active Rust target only, exact outputs checked after every shard."""
from launch import *
import time

def fetch(path):
 j=c.access()
 try:x=json.loads(c.c.remote('from pathlib import Path\nprint(Path('+repr(path)+').read_text())'))
 finally:c.c.ssh('scancel '+j)
 p=R/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x)+'\n');return x

def audit(task):
 if 'eval' not in task:return
 s=task['eval'];v=s['variant'];side=v if v in ['ar','native'] else 'mapped';suffix='_part'+str(s['worker']) if s['workers']>1 else '';x=fetch(f'measurements/{s["tag"]}_{v}/{side}{suffix}.json');assert x['complete']
 data=json.loads((R/'setup/eval.json').read_text())[:s['count']][s['worker']::s['workers']];assert [r['group_id'] for r in x['rows']]==[r['group_id'] for r in data]
 gold=json.loads((R/'measurements/check_ar/ar.json').read_text())['rows']
 if s['tag']=='architecture_full' and v!='ar':gold=sum([json.loads(p.read_text())['rows'] for p in (R/'measurements/full_ar').glob('ar_part*.json')],[]);assert len(gold)==128
 lookup={r['group_id']:r for r in gold};bad=[]
 for r in x['rows']:
  if r['group_id'] not in lookup:assert v=='ar';continue
  y=lookup[r['group_id']]
  if r['output_ids']!=y['output_ids'] or r['finish_reason']!=y['finish_reason']:bad.append(r['group_id'])
 proof={'passed':not bad,'count':len(x['rows']),'disagreements':bad,'target':'same active RustMentor LoRA'};(R/'validation'/('tokens_'+task['stage']+'.json')).write_text(json.dumps(proof,indent=2)+'\n');assert not bad,bad

def main():
 assert json.loads((R/'validation/manual_architecture_gate.json').read_text())['passed']
 tasks=json.loads((R/'setup/architecture_graph.json').read_text());p=R/'setup/architecture_done.json';done=set(json.loads(p.read_text())) if p.exists() else set();running={}
 while len(done)<len(tasks):
  c.c.reconcile();known={x['stage']:x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text())}
  ready=[t for t in tasks if t['stage'] not in done and t['stage'] not in {v['stage'] for v in running.values()} and all(d in done for d in t['deps'])]
  for t in ready:
   b=json.loads((R.parents[1]/'turing_budget.json').read_text());free=4-sum(x['gpu_count'] for x in b['active_reservations'])
   if t['stage'] in known:jid=known[t['stage']]
   elif free>=t['gpus']:jid=c.c.submit(t['stage'],t['gpus'],t['minutes'])
   else:continue
   running[jid]=t
  if running:
   raw=c.c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw')
   for line in raw.splitlines():
    a=line.split('|')
    if a[0] not in running:continue
    task=running[a[0]]
    if a[1]=='COMPLETED':
     audit(task);done.add(task['stage']);del running[a[0]];p.write_text(json.dumps(sorted(done),indent=2)+'\n');print('DONE',task['stage'],a[2],flush=True)
    elif a[1].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError((task,a))
  c.c.state(f'coding_architecture_{len(done)}_of_{len(tasks)}_moe_held')
  if len(done)<len(tasks):time.sleep(60)
 c.c.reconcile();print('CODING_ARCHITECTURES_COMPLETE_NEEDS_REPORT',flush=True)
if __name__=='__main__':main()
