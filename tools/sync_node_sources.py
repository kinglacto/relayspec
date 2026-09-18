"""Read-only node inventories and source snapshots. Never overwrite differing local files.
Only project-root metadata is walked; symlink targets are never traversed.
"""
from pathlib import Path
import sys,json,subprocess,shlex,tarfile,io,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_live_probes_20260911'))
import control as ctl
BASE='/tmp/yashas.kotre/spec_decode'
REMOTE=r'''
from pathlib import Path
import os,json,tarfile,hashlib,io,sys,stat
b=Path('/tmp/yashas.kotre/spec_decode');records=[];sources=[]
prune={'envs','.venv','venv','__pycache__','.git','.cache','hf_cache','cache','cache_safe_v1','node_modules','ipc'}
artifact={'model_staging','datasets','features','rollouts','exports','modules','checkpoints','measurements','results','validation','artifacts','weights'}
secrets={'HF_TOKEN','username','account','password','token','.env'}
code={'.py','.sh','.bash','.md','.toml','.yaml','.yml','.ini','.cfg','.patch','.diff','.txt'}
for root,dirs,files in os.walk(b,followlinks=False):
 for name in list(dirs):
  p=Path(root)/name;rel=p.relative_to(b)
  if p.is_symlink():records.append({'path':str(rel),'kind':'symlink','target':os.readlink(p)});dirs.remove(name)
  elif name in prune or 'cache' in name.lower() or name=='wheelhouse':records.append({'path':str(rel),'kind':'excluded_cache_directory'});dirs.remove(name)
 for name in files:
  p=Path(root)/name;rel=p.relative_to(b)
  if name in secrets or name.startswith('.env'):continue
  if p.is_symlink():records.append({'path':str(rel),'kind':'symlink','target':os.readlink(p)});continue
  try:st=p.stat()
  except FileNotFoundError:continue
  if not stat.S_ISREG(st.st_mode):
   records.append({'path':str(rel),'kind':'special_file_not_read','bytes':0});continue
  parts=set(rel.parts);islog=p.suffix in {'.log','.out','.err','.jsonl'} or bool(parts&{'logs','log','experiment_logs'}) or 'log' in p.stem.lower()
  isartifact=bool(parts&artifact) or p.suffix in {'.pt','.pth','.bin','.safetensors','.whl','.pdf','.zip','.tar','.gz','.parquet','.arrow','.npy','.npz','.png','.svg','.csv'}
  eligible=not islog and not isartifact and st.st_size<=1024*1024 and (p.suffix in code or (p.suffix=='.json' and not any(x in p.stem.lower() for x in ['train','eval','reference','request','dataset','capture','probe_rows'])))
  r={'path':str(rel),'kind':'source' if eligible else 'log' if islog else 'artifact','bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
  if eligible:r['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();sources.append(p)
  records.append(r)
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
 data=json.dumps(records).encode();i=tarfile.TarInfo('inventory.json');i.size=len(data);t.addfile(i,io.BytesIO(data))
 for p in sources:t.add(p,arcname='sources/'+str(p.relative_to(b)),recursive=False)
sys.stdout.buffer.write(buf.getvalue())
'''
def main():
 for node in (sys.argv[1:] or ['node06','node12']):
  ctl.c.NODE=node;lease=ctl.access()
  try:
   cmd='ssh '+node+' '+shlex.quote('cd '+BASE+' && python3 -c '+shlex.quote(REMOTE))
   data=subprocess.check_output(['ssh',ctl.c.USER+'@turing.iiit.ac.in',cmd],timeout=300)
  finally:ctl.c.ssh('scancel '+lease)
  dst=ROOT/'node_inventory'/node;dst.mkdir(parents=True,exist_ok=True)
  with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as t:
   for member in t.getmembers():
    assert not member.issym() and not member.islnk()
    target=dst/member.name;assert target.resolve().is_relative_to(dst.resolve())
   t.extractall(dst)
  records=json.loads((dst/'inventory.json').read_text());changes=[]
  for x in records:
   if x['kind']!='source':continue
   source=dst/'sources'/x['path'];assert hashlib.sha256(source.read_bytes()).hexdigest()==x['sha256']
   local=ROOT/x['path']
   if not local.resolve().is_relative_to(ROOT.resolve()):
    changes.append({'path':x['path'],'action':'local_symlink_destination_preserved_remote_snapshot_saved'});continue
   if not local.exists() and not local.is_symlink():
    local.parent.mkdir(parents=True,exist_ok=True);local.write_bytes(source.read_bytes());action='copied_missing'
   elif local.is_file() and not local.is_symlink() and hashlib.sha256(local.read_bytes()).hexdigest()==x['sha256']:action='identical'
   else:action='differing_local_preserved_remote_snapshot_saved'
   changes.append({'path':x['path'],'action':action})
  (dst/'sync_manifest.json').write_text(json.dumps({'node':node,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'changes':changes},indent=2)+'\n')
  (dst/'FILES.txt').write_text('\n'.join(x['path']+('/ [cache excluded]' if x['kind']=='excluded_cache_directory' else ' -> '+x['target'] if x['kind']=='symlink' else ' ['+str(x['bytes'])+' bytes; '+x['kind']+']') for x in sorted(records,key=lambda x:x['path']))+'\n')
  print(node,'inventoried',len(records),'synced',len(changes),'archive_bytes',len(data),flush=True)
if __name__=='__main__':main()
