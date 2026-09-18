"""Wait sparingly for the submitted screen, collect outputs and reconcile budget."""
import time,json
from pathlib import Path
import controller as c
import collect_kicad
R=Path(__file__).resolve().parent
ids=['29387','29388','29389','29390']
def main():
 for attempt in range(4):
  if attempt:time.sleep(120)
  raw=c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
  states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
  if any(s.split()[0] in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL'] for s in states.values()):c.reconcile();raise RuntimeError(states)
  if len(states)==4 and all(s=='COMPLETED' for s in states.values()):break
 else:raise RuntimeError('Screen not finished; inspect existing jobs before resuming')
 c.reconcile();collect_kicad.main()
 d=json.loads((R/'results/kicad_probe.json').read_text());assert all(x['native']['exact']==4 for x in d['targets'].values())
 b=json.loads((R.parents[1]/'turing_budget.json').read_text());usage=[x for x in b['usage_records'] if x['slurm_job_id'] in ids]
 (R/'results/kicad_gpu_usage.json').write_text(json.dumps({'jobs':usage,'charged_gpu_hours':sum(x['charged_gpu_hours'] for x in usage),'actual_gpu_hours':sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in usage),'ledger_remaining':b['remaining']},indent=2)+'\n')
 c.state('bounded_kicad_screen_complete_no_training_or_scale_up')
 print('SCREEN_FINISHED',flush=True)
if __name__=='__main__':main()
