"""Retain learned artifacts locally with byte-for-byte remote hash verification."""
import control as c
import subprocess,shlex,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent

def main():
 j=c.access()
 try:
  script="""from pathlib import Path
import json,hashlib
names=[]
for bank in ['pair','triple']:
 names.append('setup/'+bank+'_bank.pt')
 for mode in ['router','scratch']:
  names += ['modules/'+bank+'/'+mode+'/'+n for n in ['final.pt','summary.json','routing.json']]
  names.append('exports/'+bank+'/'+mode+'/mixture.pt')
names.append('setup/bank_provenance.json')
records=[]
for name in names:
 p=Path(name);records.append({'path':name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps(records))
"""
  records=json.loads(c.c.remote(script));dst=R/'backup_remote';dst.mkdir(exist_ok=True)
  command='cd '+c.REMOTE+' && tar -cf - '+shlex.join([x['path'] for x in records])
  source=subprocess.Popen(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote(command)],stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(dst)],stdin=source.stdout,check=True);source.stdout.close();assert source.wait()==0
  for x in records:
   p=dst/x['path'];assert p.stat().st_size==x['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
   dest=R/x['path'];dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():dest.write_bytes(p.read_bytes())
   elif dest.suffix=='.json':assert json.loads(dest.read_text())==json.loads(p.read_text())
   else:assert hashlib.sha256(dest.read_bytes()).hexdigest()==x['sha256']
  c.put(R/'results/checkpoint_backup.json',{'passed':True,'files':records,'bytes':sum(x['bytes'] for x in records),'remote_root':c.REMOTE,'local_backup':str(dst)})
  print('BACKUP_VERIFIED',len(records),sum(x['bytes'] for x in records))
 finally:c.c.ssh('scancel '+j)
if __name__=='__main__':main()
