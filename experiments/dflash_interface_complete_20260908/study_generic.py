"""Dependency-aware training/evaluation with exact-token validation before scale."""
from launch import *
import time

def fetch(path):
 j=c.access()
 try:x=json.loads(c.c.remote('from pathlib import Path\nprint(Path('+repr(path)+').read_text())'))
 finally:c.c.ssh('scancel '+j)
 put=R/path;put.parent.mkdir(parents=True,exist_ok=True);put.write_text(json.dumps(x)+'\n');return x

def audit(task):
 if 'shared' in task:
  from audit_shared import audit_shared
  audit_shared(task,fetch);return
 spec=task.get('probe') or task.get('full')
 if not spec:return
 d,v,tag=spec['domain'],spec['variant'],spec['tag'];side='native' if v=='native' else 'ar' if v=='ar' else 'mapped'
 suffix='' if 'probe' in task else '_part'+str(spec['worker'])
 x=fetch(f'measurements/{d}_{tag}_{v}/{side}{suffix}.json');assert x['complete']
 refs=json.loads((R/'setup/references.json').read_text())[d]['ar'];lookup={r['group_id']:r for r in refs}
 expected=[refs[i]['group_id'] for i in json.loads((R/'setup/probe_indices.json').read_text())[d]] if 'probe' in task else [r['group_id'] for r in refs][spec['worker']::4]
 assert [r['group_id'] for r in x['rows']]==expected
 bad=[r['group_id'] for r in x['rows'] if r['output_ids']!=lookup[r['group_id']]['output_ids'] or r['finish_reason']!=lookup[r['group_id']]['finish_reason']]
 proof={'passed':not bad,'count':len(x['rows']),'disagreements':bad,'reference':'same active target LoRA AR; inherited matching settings'}
 (R/'validation'/('tokens_'+task['stage']+'.json')).write_text(json.dumps(proof,indent=2)+'\n');assert not bad,(task['stage'],bad)

def main(graph_name,done_name):
 assert json.loads((R/'validation/manual_gate_architecture.json').read_text())['passed']
 tasks=json.loads((R/'setup'/graph_name).read_text());done=set(json.loads((R/'setup'/done_name).read_text())) if (R/'setup'/done_name).exists() else set();running={}
 while len(done)<len(tasks):
  c.c.reconcile();known={x['stage']:x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text())}
  # Existing jobs first. Ready evaluation/compression gets priority to expose failures early.
  ready=[t for t in tasks if t['stage'] not in done and t['stage'] not in {v['stage'] for v in running.values()} and all(d in done for d in t['deps'])]
  ready.sort(key=lambda t:(0 if t['stage'] in known else 1,0 if 'probe' in t else 1 if t['stage'].startswith('compress') else 3 if 'full' in t else 2))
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
    t=running[a[0]]
    if a[1]=='COMPLETED':
     audit(t);done.add(t['stage']);del running[a[0]];(R/'setup'/done_name).write_text(json.dumps(sorted(done),indent=2)+'\n');print('DONE',t['stage'],a[2],flush=True)
    elif a[1].split()[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError((t,a))
  c.c.state(f'{graph_name}_{len(done)}_of_{len(tasks)}')
  if len(done)<len(tasks):time.sleep(60)
 c.c.reconcile();print('GRAPH_COMPLETE',graph_name,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--graph',required=True);p.add_argument('--done',required=True);a=p.parse_args();main(a.graph,a.done)
