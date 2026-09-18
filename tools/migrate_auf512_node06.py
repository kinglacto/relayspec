"""Rescue only selected artifacts; every promoted file receives matching SHA-256."""
import subprocess,shlex,json,time
from pathlib import Path
m=Path('/home/yashas.kotre/spec_decode/migration_node06_20260912');xs=json.loads((m/'files.json').read_text());root='/tmp/yashas.kotre/spec_decode';results=[]
def remote(node,script):return subprocess.check_output(['ssh',node,'python3 -c '+shlex.quote(script)],text=True)
for x in sorted(xs,key=lambda x:x['bytes']):
 p=root+'/'+x['path'];t=time.time()
 try:
  s="from pathlib import Path;import hashlib\np=Path("+repr(p)+");h=hashlib.sha256()\nwith p.open('rb') as f:\n for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)\nprint(h.hexdigest())"
  expected=remote('node12',s).strip()
  receiver="""from pathlib import Path
import sys,hashlib,os
p=Path(P);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.migration');h=hashlib.sha256();n=0
with tmp.open('wb') as f:
 while True:
  b=sys.stdin.buffer.read(8*1024**2)
  if not b:break
  f.write(b);h.update(b);n+=len(b)
 f.flush();os.fsync(f.fileno())
assert n==SIZE and h.hexdigest()==HASH,(n,h.hexdigest())
h2=hashlib.sha256()
with tmp.open('rb') as f:
 for b in iter(lambda:f.read(8*1024**2),b''):h2.update(b)
assert h2.hexdigest()==HASH
tmp.replace(p)
""".replace('P)',repr(p)+')').replace('SIZE',str(x['bytes'])).replace('HASH',repr(expected))
  a=subprocess.Popen(['ssh','node12','cat '+shlex.quote(p)],stdout=subprocess.PIPE)
  b=subprocess.Popen(['ssh','node06','python3 -c '+shlex.quote(receiver)],stdin=a.stdout);a.stdout.close();br=b.wait();ar=a.wait();assert(ar,br)==(0,0)
  results.append(dict(**x,sha256=expected,state='verified',seconds=time.time()-t))
 except Exception as e:results.append(dict(**x,state='failed',error=repr(e)))
 (m/'status.json').write_text(json.dumps(dict(state='running',files=results),indent=2));print(results[-1],flush=True)
(m/'status.json').write_text(json.dumps(dict(state='complete' if all(x['state']=='verified' for x in results) else 'partial',files=results),indent=2))
