from pathlib import Path
import subprocess,shlex
import control as c
def fetch(names):
 j=c.access()
 try:
  p=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh '+c.c.NODE+' '+shlex.quote('cd '+c.REMOTE+' && tar --exclude=setup/jobs.json --exclude=resume.pt --exclude=first_gradient.pt -cf - '+shlex.join(names))],stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(c.R)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 finally:c.c.ssh('scancel '+j)
if __name__=='__main__':
 import sys
 fetch(sys.argv[1:])
