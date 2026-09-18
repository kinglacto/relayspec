"""Durable bounded task queue; respects all assistant GPU reservations."""
from launch import *
import time

def run(tasks):
 # tasks are stage/gpus/minutes dictionaries; recipes must already be synced.
 pending=list(tasks);running={}
 while pending or running:
  c.c.reconcile()
  known={x['stage']:x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text())}
  for task in list(pending):
   s=task['stage'];budget=json.loads((R.parents[1]/'turing_budget.json').read_text());free=4-sum(x['gpu_count'] for x in budget['active_reservations'])
   if s in known:jid=known[s]
   elif free>=task['gpus']:jid=c.c.submit(s,task['gpus'],task['minutes'])
   else:continue
   running[jid]=task;pending.remove(task)
  if running:
   raw=c.c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw')
   for line in raw.splitlines():
    a=line.split('|')
    if a[0] not in running:continue
    if a[1]=='COMPLETED':print('DONE',running[a[0]]['stage'],a[2],flush=True);del running[a[0]]
    elif a[1].split()[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError((running[a[0]],a))
  if pending or running:time.sleep(60)
 c.c.reconcile()

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('queue');a=p.parse_args();c.c.state('running_'+a.queue);run(json.loads((R/'setup'/a.queue).read_text()));c.c.state('finished_'+a.queue)
