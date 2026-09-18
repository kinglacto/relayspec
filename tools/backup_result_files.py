"""Local, checksum-verified result snapshots; no weights, datasets or verbose logs."""
from pathlib import Path
import subprocess,shlex,json,sys,tarfile,hashlib,datetime,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf512_20260912'))
import controller as c
REMOTE=r'''
from pathlib import Path
import os,json,stat,sys,tarfile,io,hashlib
r=Path(os.environ['SD_BACKUP_ROOT']);mode=sys.argv[1];manifest=Path(sys.argv[2])
prune={'upstream','envs','venv','.venv','.git','__pycache__','node_modules','model_staging','datasets','features','feature_cache','feature_caches','dense_features','rollouts','weights','ipc','wheelhouse','backups','setup_ioerror_quarantine'}
suffixes={'.json','.jsonl','.csv','.tsv','.md','.png','.svg','.pdf'}
errors=[];files=[];links=[]
def err(e):errors.append(dict(path=str(getattr(e,'filename','')),error=str(e)))
if mode=='scan':
 for base in [r/'experiments',r/'experiment_logs']:
  for d,ds,fs in os.walk(base,followlinks=False,onerror=err):
   ds[:]=[n for n in ds if n not in prune and 'cache' not in n.lower() and not (Path(d)/n).is_symlink()]
   for n in fs:
    p=Path(d)/n;rel=p.relative_to(r)
    try:
     if p.is_symlink():
      if p.suffix in suffixes:links.append(dict(path=str(rel),target=os.readlink(p)))
      continue
     st=p.stat()
     if not stat.S_ISREG(st.st_mode) or p.suffix not in suffixes:continue
     parts=set(rel.parts);stem=p.stem.lower()
     if any(w in stem for w in ['debug','trace','profiler']):continue
     if p.suffix!='.md' and any(w in stem for w in ['rollout','request','reference','train_data','train_prompts','eval_prompts','tokenized']):continue
     if 'exports' in parts:continue
     if 'setup' in parts and not any(w in stem for w in ['summary','config','recipe','manifest','result','timing','agreement','variant']):continue
     if p.suffix in {'.png','.svg','.pdf'} and not any(w in parts for w in ['results','plots','figures','reports','analysis']):continue
     if p.suffix=='.md' or any(w in parts for w in ['results','measurements','metrics','reports','analysis','modules','checkpoints','validation','setup']) or any(w in stem for w in ['result','summary','agreement','metric','report','timing','history','acceptance']):
      files.append(dict(path=str(rel),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    except OSError as e:err(e)
 for name in ['ignore.md','interp.md']:
  p=r/name
  try:
   if p.is_file():files.append(dict(path=name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns))
  except OSError as e:err(e)
 out=dict(files=files,errors=errors,symlinks=links,bytes=sum(x['bytes'] for x in files));manifest.write_text(json.dumps(out));print(json.dumps(out))
else:
 xs=json.loads(manifest.read_text());done=[]
 with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
  for x in xs['files']:
   p=r/x['path']
   try:
    # Only result files; bounded by scanned global budget. Read an atomic snapshot.
    with p.open('rb') as f:
     before=os.fstat(f.fileno());data=f.read();after=os.fstat(f.fileno())
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise OSError('file changed during read; omitted')
    info=tarfile.TarInfo('files/'+x['path']);info.size=len(data);info.mtime=before.st_mtime
    t.addfile(info,io.BytesIO(data));done.append(dict(path=x['path'],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),mtime_ns=before.st_mtime_ns))
   except OSError as e:errors.append(dict(path=x['path'],error=str(e)))
  raw=json.dumps(dict(files=done,errors=xs['errors']+errors,symlinks=xs['symlinks'],snapshot=True)).encode();i=tarfile.TarInfo('manifest.json');i.size=len(raw);t.addfile(i,io.BytesIO(raw))
'''
def main():
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');dst=ROOT/'results_backup'/stamp;dst.mkdir(parents=True);leases={};plans={};meta='/home/yashas.kotre/spec_decode/result_backup_'+stamp
 try:
  c.ssh('mkdir -p '+shlex.quote(meta))
  subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','cat > '+meta+'/snapshot.py'],input=REMOTE.encode(),check=True)
  for node in ['node06','node12']:
   args=shlex.join(['env','SD_BACKUP_ROOT=/scratch/'+node+'/yashas.kotre/spec_decode','python3',meta+'/snapshot.py','scan',meta+'/'+node+'.json'])
   raw=c.ssh(args);plans[node]=json.loads(raw)
   (dst/(node+'_inventory.json')).write_text(raw)
   print('INVENTORY',node,len(plans[node]['files']),plans[node]['bytes'],'errors',len(plans[node]['errors']),flush=True)
  total=sum(x['bytes'] for x in plans.values());assert total<=3_000_000_000,('Selected results exceed 3GB; revise selection before transfer',total)
  dedup={};counts={}
  for node in ['node06','node12']:
   archive=dst/(node+'.tar.gz');args=shlex.join(['env','SD_BACKUP_ROOT=/scratch/'+node+'/yashas.kotre/spec_decode','python3',meta+'/snapshot.py','pack',meta+'/'+node+'.json'])
   with archive.open('wb') as f:subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in',args],stdout=f,check=True)
   out=dst/node;out.mkdir()
   with tarfile.open(archive,'r:gz') as t:
    for item in t:
     assert item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
     p=out/item.name;p.parent.mkdir(parents=True,exist_ok=True)
     with t.extractfile(item) as a,p.open('wb') as b:
      import shutil;shutil.copyfileobj(a,b)
   manifest=json.loads((out/'manifest.json').read_text());unique=0;reused=0
   for x in manifest['files']:
    p=out/'files'/x['path'];h=hashlib.sha256()
    with p.open('rb') as f:
     for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    assert h.hexdigest()==x['sha256'] and p.stat().st_size==x['bytes'],str(p)
    k=(x['sha256'],x['bytes'])
    if k in dedup:
     p.unlink();os.link(dedup[k],p);reused+=1
    else:dedup[k]=p;unique+=x['bytes']
   counts[node]=dict(files=len(manifest['files']),bytes=sum(x['bytes'] for x in manifest['files']),unique_bytes_added=unique,identical_files_hardlinked=reused,errors=manifest['errors'])
   archive.unlink();print('BACKED_UP',node,json.dumps({k:v for k,v in counts[node].items() if k!='errors'}),'errors',len(counts[node]['errors']),flush=True)
  (dst/'summary.json').write_text(json.dumps(counts,indent=2));(ROOT/'results_backup/LATEST').write_text(str(dst.relative_to(ROOT))+'\n')
  print('DONE',str(dst),flush=True)
 finally:
  for j in leases.values():c.ssh('scancel '+j)
if __name__=='__main__':main()
