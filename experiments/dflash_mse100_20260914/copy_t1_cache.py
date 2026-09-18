"""Copy the pinned 8k cache between our scratch roots, then release node09 fitting."""
import hashlib,json,subprocess,time
from pathlib import Path
src=Path('/scratch/node08/yashas.kotre/spec_decode/experiments')
dst=Path('/scratch/node09/yashas.kotre/spec_decode/experiments')
family='dflash_mse100_20260914'
source=src/'dflash_phase2_20260913/cache/T1';target=dst/'dflash_phase2_20260913/cache/T1'
filelist=src/family/'cache_copy_files.txt';names=filelist.read_text().splitlines();assert len(names)==8192 and len(set(names))==8192
receipt=dst/family/'validation/T1_full8k_cache_copy.json';assert not receipt.exists()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
# Rsync's size/mtime skip is permitted only for previously checksum-verified files.
existing={}
for name in names:
 p=target/name
 if p.exists():
  a,b=sha(source/name),sha(p);assert a==b,(name,'existing receiver mismatch');existing[name]=a
started=time.time()
command=['rsync','-a','--files-from='+str(filelist),str(source)+'/',str(target)+'/']
# New transferred files are verified by rsync's whole-file transfer checksum.
# --checksum would additionally read every source file before transferring;
# that pass is unnecessary because all pre-existing files were checked above.
subprocess.run(command,check=True)
assert all((target/n).is_file() and (target/n).stat().st_size==(source/n).stat().st_size for n in names)
result={'complete':True,'records':len(names),'bytes':sum((target/n).stat().st_size for n in names),'seconds':time.time()-started,'source':str(source),'target':str(target),'filelist_sha256':sha(filelist),'command':command,'rsync_returncode':0,'verification':'Existing receiver files SHA256 equal; new transfers verified by rsync whole-file transfer checksum; all 8192 final lengths equal. Training reader additionally validates record IDs/token hashes and contract hashes.','preexisting_sha256':existing}
tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(receipt)
print(json.dumps({k:v for k,v in result.items() if k!='preexisting_sha256'}),flush=True)
