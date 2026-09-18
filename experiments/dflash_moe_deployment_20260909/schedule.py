"""Finite dependency scheduler. Audits raw output equality before releasing full jobs."""
from launch import *
import time,argparse

def audit(task):
 if 'measurement' in task:
  path=task['measurement'];x=c.fetch(path);assert x['complete'];refs=json.loads((R/'setup/references.json').read_text());D=['math','kicad','rust'];bad=[]
  for row in x['rows']:
   ref={r['group_id']:r for r in refs[D[row['domain']]]['ar']}[row['group_id']]
   if row['output_ids']!=ref['output_ids'] or row['finish_reason']!=ref['finish_reason']:bad.append({'domain':row['domain'],'group_id':row['group_id']})
   if x['mode']!='ar':
    assert row['accepted_draft_tokens']<=row['proposed_draft_tokens']
  proof={'passed':not bad,'count':len(x['rows']),'disagreements':bad,'reference':'same active target LoRA AR, unchanged messages and greedy cap'}
  c.put(R/'validation'/('tokens_'+task['stage']+'.json'),proof);assert not bad,(task['stage'],bad)
 if 'validation' in task:assert c.fetch(task['validation'])['passed']
 if 'summary' in task:
  c.fetch(task['summary'])
  if task['stage'].startswith('fit_'):c.fetch(task['summary'].replace('summary.json','routing.json'))

def main(graph):
 tasks=json.loads((R/'setup'/f'{graph}_graph.json').read_text());donepath=R/'setup'/f'{graph}_done.json';done=set(json.loads(donepath.read_text())) if donepath.exists() else set();running={}
 if graph=='full':assert json.loads((R/'validation/manual_gate.json').read_text())['passed']
 c.sync()
 while len(done)<len(tasks):
  c.c.reconcile();jp=R/'setup/jobs.json';known={x['stage']:x['slurm_job_id'] for x in json.loads(jp.read_text())} if jp.exists() else {}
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
    t=running[a[0]]
    if a[1]=='COMPLETED':
     audit(t);done.add(t['stage']);del running[a[0]];c.put(donepath,sorted(done));print('DONE',t['stage'],a[2],flush=True)
    elif a[1].split()[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError((t,a))
  c.c.state(f'{graph}_{len(done)}_of_{len(tasks)}')
  if len(done)<len(tasks):time.sleep(60)
 c.c.reconcile();print('GRAPH_COMPLETE',graph,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('graph',choices=['check','full']);main(p.parse_args().graph)
