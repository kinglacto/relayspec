"""Run the bounded stage controller and preserve its one substantive local report."""
from pathlib import Path
import subprocess,sys,json,time,shlex,datetime
import controller_resilient as c
R=Path(__file__).resolve().parent
try:
 subprocess.run([sys.executable,str(R/'controller_resilient.py'),'pipeline'],check=True)
 cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=1','--mem=2G','--time=10','--job-name=sd-length-preserve','--output='+c.REMOTE+'/setup/preserve-%j.log','--wrap','exec timeout 540 sleep 530']
 jid=c.ssh(shlex.join(cmd)).strip().split(';')[0]
 try:
  for _ in range(60):
   if 'RUNNING' in c.ssh('squeue -h -j '+jid+' -o %T'):break
   time.sleep(5)
  script="from pathlib import Path\nimport json\nr=Path('.')\nprint(json.dumps({p:(r/p).read_text() for p in ['evaluation2048/summary.json','evaluation2048/report.md','features/retention_manifest.json','state.json','setup/jobs.json']}))"
  data=json.loads(c.remote(script));(R/'results').mkdir(exist_ok=True)
  for src,dest in [('evaluation2048/summary.json','results/summary.json'),('evaluation2048/report.md','results/report.md'),('features/retention_manifest.json','features/retention_manifest.json'),('state.json','state.json')]: (R/dest).write_text(data[src])
  log=c.ROOT/'experiment_logs/2026-09-05_dflash_rollout_length.md'
  assert not log.exists(),'Never overwrite another substantive report'
  log.write_text(data['evaluation2048/report.md']+'\nLocal source: [file index](../experiments/'+R.name+'/FILES.md). Full metrics: [summary](../experiments/'+R.name+'/results/summary.json). Parent: [512-token training pilot](2026-09-05_dflash_transfer_cost_pilot.md).\n')
  with (c.ROOT/'plan.md').open('a') as f:f.write('\nRollout length increase study completed; see `experiment_logs/2026-09-05_dflash_rollout_length.md`. Full ablation sweep remains deferred.\n')
  with (c.ROOT/'directory_structure.md').open('a') as f:f.write('\nRollout length study completed. Local `results/summary.json`, `results/report.md`, feature retention manifest and the single substantive experiment log are preserved. Raw vectors/tokens remain in its node12 family.\n')
  c.reconcile();print('STUDY_COMPLETE',str(log),flush=True)
 finally:c.ssh('scancel '+jid)
except Exception as e:
 c.state('stopped: '+repr(e));raise
