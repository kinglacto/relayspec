"""Delete only unchanged, audited, unused historical LoRA MSE100 feature tensors."""
from pathlib import Path
import json, os, socket, time, gzip, shutil, hashlib

root=Path('/tmp/yashas.kotre/spec_decode')
out=root/'maintenance/cache_cleanup_20260921'
audit=out/(socket.gethostname()+'_audit.json')
data=json.loads(audit.read_text())
chosen=[x for x in data['candidates'] if x['eligible']]
assert chosen
files=[]
for c in chosen:
    folder=root/c['path']
    assert folder.parent==root/'experiments/dflash_mse100_20260914/paired'
    assert folder.name in ['math','nanocoder','kicad']
    assert c['rows']==4096 and not c['errors']
    assert not c['live_references'] and not c['symlink_references'] and not c['expansion_family_references']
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
        assert 'dflash_mse100_20260914' not in cmd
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
    (folder/'CACHE_REMOVED.json').write_text(json.dumps(dict(reason='User-authorized cleanup; unused historical LoRA MSE100 features; source token sequences, fitted checkpoints and results preserved',audit=str(audit.with_suffix('.json.gz')),timestamp=time.time()),indent=2)+'\n')
receipt['verified_no_remaining_pt']=True
(out/(socket.gethostname()+'_deletion.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='removed'}),flush=True)
