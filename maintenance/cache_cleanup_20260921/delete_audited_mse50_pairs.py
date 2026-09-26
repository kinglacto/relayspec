"""Delete only unchanged, audited, unused historical LoRA MSE50 feature tensors."""
from pathlib import Path
import json, os, socket, time, gzip, shutil, hashlib

root=Path('/tmp/yashas.kotre/spec_decode')
out=root/'maintenance/cache_cleanup_20260921'
audit=out/(socket.gethostname()+'_audit.json')
data=json.loads(audit.read_text())
chosen=[x for x in data['candidates'] if '/dflash_mse50_20260914/paired/' in x['path']]
# Manual source review: expansion references this family only for T1 cross-transfer
# cache/prompt_response/T1 and sampling.py, never its paired LoRA features.
assert chosen
files=[]
for path in (root/'experiments/paper_expansion_20260919').rglob('*'):
    if path.is_file() and path.suffix in {'.json','.jsonl','.py','.sh','.sbatch'}:
        with path.open(errors='replace') as stream:
            carry=''
            while chunk:=stream.read(1024*1024):
                chunk=carry+chunk
                assert 'dflash_mse50_20260914/paired' not in chunk, str(path)
                carry=chunk[-100:]
for c in chosen:
    folder=root/c['path']
    assert folder.parent==root/'experiments/dflash_mse50_20260914/paired'
    assert folder.name in ['math','nanocoder','kicad']
    assert c['rows']==4096 and not c['errors']
    assert not c['live_references'] and not c['symlink_references'] 
    for f in c['files']:
        p=root/f['path'];st=p.lstat()
        assert p.parent==folder and p.suffix=='.pt' and not p.is_symlink()
        assert st.st_uid==os.getuid() and (st.st_ino,st.st_size,st.st_mtime_ns)==(f['inode'],f['size'],f['mtime_ns'])
        for r in f['rows']:assert (root/r['source']).is_file()
        files.append((p,f))
# Check live users' same-account processes again immediately before mutation.
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid!=os.getuid():continue
        cmd=(proc/'cmdline').read_bytes().decode(errors='replace')
        assert 'dflash_mse50_20260914/train_lora.py' not in cmd and 'dflash_mse50_20260914/capture_lora.py' not in cmd
        maps=(proc/'maps').read_text()
        for c in chosen:assert str(root/c['path']) not in maps
        for fd in (proc/'fd').iterdir():
            try:dest=os.readlink(fd)
            except OSError:continue
            for c in chosen:assert not dest.startswith(str(root/c['path'])+'/')
    except (OSError,PermissionError):pass
sha=hashlib.sha256()
with audit.open('rb') as src,gzip.open(audit.with_suffix('.json.gz'),'wb') as dst:
    while chunk:=src.read(1024*1024):sha.update(chunk);dst.write(chunk)
receipt=dict(node=socket.gethostname(),timestamp=time.time(),audit_sha256=sha.hexdigest(),removed=[],allocated_bytes_removed=0)
for p,f in files:
    p.unlink()
    receipt['removed'].append({k:f[k] for k in ['path','size','blocks','inode','mtime_ns']})
    receipt['allocated_bytes_removed']+=f['blocks']*512
for c in chosen:
    folder=root/c['path'];assert not list(folder.glob('*.pt'))
    (folder/'CACHE_REMOVED.json').write_text(json.dumps(dict(reason='User-authorized cleanup; unused historical LoRA MSE50 features; source token sequences, fitted checkpoints and results preserved',audit=str(audit.with_suffix('.json.gz')),timestamp=time.time()),indent=2)+'\n')
receipt['verified_no_remaining_pt']=True
(out/(socket.gethostname()+'_mse50_deletion.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='removed'}),flush=True)
