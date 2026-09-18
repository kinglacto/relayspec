"""Bounded four-GPU benchmark controller. Launch only with audited scale gate."""
from pathlib import Path
import json,time,subprocess,shlex
import control as c
import launch
R=Path(__file__).resolve().parent

def fetch():
 j=c.access()
 try:
  p=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cd '+c.REMOTE+' && tar -cf - measurements validation setup/*server.log setup/full*-*.log')],stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(R)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 finally:c.c.ssh('scancel '+j)
def main():
 assert not (R/'results/summary.json').exists(), 'Completed family; preserve results and use a new family for another run'
 assert json.loads((R/'validation/scale_gate.json').read_text())['passed']
 stages=[launch.stage(m,'full',n,18430+i) for i,(n,m) in enumerate([(6,'native'),(6,'mapped'),(12,'native'),(12,'mapped')])]
 c.sync();ids=[c.c.submit(s,minutes=45) for s in stages];c.c.state('full_concurrent_http_benchmark')
 while True:
  time.sleep(180)
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State');states={a[0]:a[1] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print(states,flush=True)
  if any(v.split()[0] in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'] for v in states.values()):fetch();c.c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(v=='COMPLETED' for v in states.values()):break
 c.c.reconcile();fetch();c.c.state('complete_pending_result_review')
if __name__=='__main__':main()
