"""Transfer verified local assets only into node06 project scope."""
import control as c
import json,shlex,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent

def main():
 c.sync()
 args=['sbatch','--parsable','--account='+c.c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node06','--cpus-per-task=1','--mem=2G','--time=60','--job-name=sd-prometheus-stage','--output=/dev/null','--wrap','sleep 3500']
 jid=c.c.ssh(shlex.join(args)).strip().split(';')[0]
 try:
  for _ in range(100):
   if 'RUNNING' in c.c.ssh('squeue -h -j '+jid+' -o %T'):break
   time.sleep(3)
  else:raise RuntimeError('Staging allocation queued')
  shell='ssh -J '+c.c.USER+'@turing.iiit.ac.in'
  for name in ['target','data']:
   subprocess.run(['rsync','-a','--partial','--info=progress2','--exclude=.cache','--exclude=*.download','-e',shell,str(R/name),c.c.USER+'@node06:'+c.REMOTE+'/'],check=True)
  script="""import json,hashlib
from pathlib import Path
x=json.loads(Path('setup/download.json').read_text())
for name,digest in x['files'].items():
 p=Path(name);assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
print('REMOTE_ASSETS_VERIFIED')
"""
  print(c.c.remote(script),flush=True)
 finally:c.c.ssh('scancel '+jid)
if __name__=='__main__':main()
