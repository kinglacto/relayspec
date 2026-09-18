"""Run one manifest job under an existing allocation. No sbatch submission."""
import argparse,subprocess,sys
from common import *
def command(job):
 c=str(R/'configs'/f'{job["pair"]}.json');stage=job['stage'];args=['--config',c]
 if stage=='capture':file='capture.py';args+=['--examples',str(job['examples'])]
 elif stage=='train':return ['torchrun','--standalone','--nproc_per_node=2',str(R/'train.py'),*args,'--cell',job['id']]
 elif stage=='eval':
  file='evaluate.py';args+=['--task',job['task'],'--method',job.get('method','mapped')]
  if job.get('cell'):args+=['--cell',job['cell']]
  if job.get('probe'):args+=['--probe',job['probe']]
 elif stage in ['probe','geometry']:file='probes.py';args+=['--mode',job.get('probe','geometry')]
 elif stage=='serve_export':file='serve_export.py'
 elif stage=='serve':file='serve.py';args+=['--method',job['method'],'--clients',str(job['clients'])]
 else:raise ValueError(stage)
 return [sys.executable,str(R/file),*args]
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--show-command',action='store_true');a=p.parse_args()
 jobs=read(R/'setup/manifest.json')['jobs'];job=next(j for j in jobs if j['id']==a.job)
 if a.show_command:print(command(job));return
 c=config(R/'configs'/f'{job["pair"]}.json');release(c,job['release'])
 for dependency in job['dependencies']:
  # Scheduler handles dependencies; payloads validate their actual artifacts as well.
  assert any(j['id']==dependency for j in jobs)
 subprocess.run(command(job),check=True,cwd=ROOT)
if __name__=='__main__':main()
