"""Hash a tar stream at both endpoints; extract only into a fresh backup directory."""
import sys,subprocess,hashlib,json,time,os
from pathlib import Path
mode,root,manifest,status=sys.argv[1:];root=Path(root);status=Path(status)
h=hashlib.sha256();n=0;t=time.time();last=t
limit=int(os.environ.get("BACKUP_MAX_BYTES", "0"))

def progress(state):
 p=status.with_suffix('.tmp');p.write_text(json.dumps({'state':state,'bytes':n,'seconds':time.time()-t,'MB_s':n/max(time.time()-t,.001)/1e6,'sha256':h.hexdigest() if state=='complete' else None}));p.replace(status)
if mode=='send':
 cmd=['tar','--no-recursion','--null','-C',str(root),'-cf','-','-T',manifest]
 p=subprocess.Popen(cmd,stdout=subprocess.PIPE)
 try:
  while True:
   b=p.stdout.read(4*1024**2)
   if not b:break
   assert not limit or n+len(b)<=limit, "Transfer byte cap exceeded"
   h.update(b);n+=len(b);sys.stdout.buffer.write(b)
   if time.time()-last>10:progress('running');last=time.time()
  sys.stdout.buffer.flush();assert p.wait()==0,'source tar failed'
 except BaseException:
  p.kill();p.wait();progress('failed');raise
else:
 root.mkdir(parents=True,exist_ok=True)
 p=subprocess.Popen(['tar','--no-same-owner','-C',str(root),'-xf','-'],stdin=subprocess.PIPE)
 try:
  while True:
   b=sys.stdin.buffer.read(4*1024**2)
   if not b:break
   h.update(b);n+=len(b);p.stdin.write(b)
   if time.time()-last>10:progress('running');last=time.time()
  p.stdin.close();assert p.wait()==0,'destination tar failed'
 except BaseException:
  p.kill();p.wait();progress('failed');raise
progress('complete')
