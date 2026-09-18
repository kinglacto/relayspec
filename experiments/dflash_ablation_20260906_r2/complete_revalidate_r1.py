"""Complete the already authorized cross-size revalidation and update old reports."""
import json,subprocess,shlex
from pathlib import Path
import revalidate_r1 as r
import report_revalidate_r1 as report

def main():
 try:r.launch('full')
 except BaseException:
  b=json.loads((r.R.parents[1]/'turing_budget.json').read_text())
  ids=[x['slurm_job_id'] for x in b['active_reservations'] if x.get('family')==r.R.name and 'revalidate_full_' in x.get('reservation_id','') and x.get('slurm_job_id')]
  if ids:r.s.c.ssh('scancel '+','.join(ids))
  r.s.c.reconcile();r.fetch('full');r.s.c.state('cross_size_revalidation_stopped_pending_disagreement_audit')
  raise
 report.main()
 root=r.R.parents[1]
 names=[str(p.relative_to(root)) for p in r.R.glob('*revalidate*.py')]
 for family in [r.R,root/'experiments/dflash_rollout_length_20260905',root/'experiments/dflash_transfer_cost_pilot_20260905',root/'experiments/dflash_transfer_confirm512_20260905']:
  names += [str(p.relative_to(root)) for p in (family/'results').rglob('*') if p.is_file()]
 names += [str(p.relative_to(root)) for p in r.R.glob('validation/revalidate_*')]
 names += ['experiment_logs/'+n for n in ['2026-09-06_dflash_reduced_ablation.md','2026-09-05_dflash_rollout_length.md','2026-09-05_dflash_transfer_cost_pilot.md','2026-09-05_dflash_transfer_confirm512.md']]
 j=r.s.access()
 try:
  tar=subprocess.Popen(['tar','-cf','-','-C',str(root),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',r.s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('tar -xf - -C /tmp/yashas.kotre/spec_decode')],stdin=tar.stdout,check=True)
  tar.wait();assert tar.returncode==0
 finally:r.s.c.ssh('scancel '+j)
 r.s.c.state('cross_size_revalidation_complete_20_pipelines')
if __name__=='__main__':main()
