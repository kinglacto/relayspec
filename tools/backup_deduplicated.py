"""Master-side backup: content-addressed coverage, reusing existing node12 files."""
import json,subprocess,shlex,time,sys
from pathlib import Path
meta=Path(sys.argv[1]);cfg=json.loads((meta/'config.json').read_text());root='/tmp/yashas.kotre/spec_decode'
def status(**kw):
 p=meta/'status.tmp';p.write_text(json.dumps(kw,indent=2));p.replace(meta/'status.json')
def remote(node,script):
 return subprocess.check_output(['ssh','-o','ServerAliveInterval=15',node,'python3 -c '+shlex.quote(script)],text=True)
def upload_json(name,obj): (meta/name).write_text(json.dumps(obj))
try:
 status(state='waiting_for_existing_transfer')
 while True:
  old=json.loads(Path(cfg['previous_status']).read_text())
  if old['state'] in ['complete','failed']:break
  time.sleep(30)
 status(state='inventory_and_hash_source')
 raw=subprocess.check_output(['ssh','node06','python3 '+str(meta/'backup_node06_inventory.py')],text=True)
 inv=json.loads(raw);upload_json('source_inventory.json',inv)
 xs=[x for x in inv['files'] if x['type']=='file' and not(x['category']=='exports' and x['bytes']>16*1024**2)]
 upload_json('selected.json',xs)
 common='''import json,hashlib,os
from pathlib import Path
root=Path('/tmp/yashas.kotre/spec_decode')
def digest(p):
 before=p.stat();h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 after=p.stat()
 if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('File changed: '+str(p))
 return h.hexdigest()
'''
 script=common+f"xs=json.loads(Path({str(meta/'selected.json')!r}).read_text())\nfor x in xs:\n x['sha256']=digest(root/x['path'])\nprint(json.dumps(xs))"
 xs=json.loads(remote('node06',script));upload_json('source_hashes.json',xs)
 status(state='hash_existing_destination',source_files=len(xs))
 sizes=sorted(set(x['bytes'] for x in xs));upload_json('sizes.json',sizes)
 script=common+f"""sizes=set(json.loads(Path({str(meta/'sizes.json')!r}).read_text()));out=[]
for base in [root/'experiments',root/'backups']:
 for d,ds,fs in os.walk(base,followlinks=False):
  for f in fs:
   p=Path(d)/f
   if p.is_symlink() or p.stat().st_size not in sizes:continue
   try:out.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p)))
   except (OSError,RuntimeError):continue
print(json.dumps(out))
"""
 existing=json.loads(remote('node12',script));upload_json('existing_hashes.json',existing)
 byhash={(x['bytes'],x['sha256']):x['path'] for x in existing};copy=[];coverage=[]
 for x in xs:
  k=(x['bytes'],x['sha256'])
  if k not in byhash:
   copy.append(x);byhash[k]=cfg['destination_relative']+'/'+x['path']
  coverage.append(dict(source=x['path'],destination=byhash[k],bytes=x['bytes'],sha256=x['sha256']))
 upload_json('coverage.json',coverage);upload_json('inventory.json',dict(files=copy));(meta/'paths.nul').write_bytes(b''.join(x['path'].encode()+b'\0' for x in copy))
 size=sum(x['bytes'] for x in copy)
 status(state='transferring',missing_unique_bytes=size,missing_files=len(copy),covered_files=len(xs))
 dest=root+'/'+cfg['destination_relative'];remote('node12',f"from pathlib import Path\nPath({dest!r}).mkdir(parents=True,exist_ok=True)")
 free=int(remote('node12',f"import shutil\nprint(shutil.disk_usage({dest!r}).free)"));assert free>size+50*1024**3
 def command(mode,r,name):return shlex.join(['ionice','-c','3','nice','-n','10','python3',str(meta/'backup_stream.py'),mode,r,str(meta/'paths.nul'),str(meta/name)])
 a=subprocess.Popen(['ssh','node06',command('send',root,'source_stream.json')],stdout=subprocess.PIPE)
 b=subprocess.Popen(['ssh','node12',command('receive',dest,'destination_stream.json')],stdin=a.stdout);a.stdout.close()
 br=b.wait();ar=a.wait();assert (ar,br)==(0,0),(ar,br)
 sa=json.loads((meta/'source_stream.json').read_text());sb=json.loads((meta/'destination_stream.json').read_text());assert sa['sha256']==sb['sha256'] and sa['bytes']==sb['bytes']
 status(state='verifying_new_files',transferred_bytes=sa['bytes'])
 script=common+f"xs=json.loads(Path({str(meta/'inventory.json')!r}).read_text())['files']\nfor x in xs:\n assert digest(Path({dest!r})/x['path'])==x['sha256'],x['path']\nprint(len(xs))"
 remote('node12',script)
 remote('node12',f"import shutil\nshutil.copyfile({str(meta/'coverage.json')!r},{(dest+'/COVERAGE.json')!r})\nshutil.copyfile({str(meta/'source_inventory.json')!r},{(dest+'/SOURCE_INVENTORY.json')!r})")
 status(state='complete',covered_files=len(xs),unique_new_files=len(copy),transferred_bytes=sa['bytes'],coverage=str(meta/'coverage.json'),source_deleted=False)
except BaseException as e:
 status(state='failed',error=repr(e),partial_preserved=True);raise
finally:
 for j in cfg['leases']:subprocess.run(['scancel',j])
