"""Read-only audit of obsolete LoRA MSE paired tensors; CPU metadata only."""
from pathlib import Path
import os, json, hashlib, socket, time
import torch

torch.set_num_threads(1)
root = Path('/tmp/yashas.kotre/spec_decode')
out = root / 'maintenance/cache_cleanup_20260921'
out.mkdir(parents=True, exist_ok=True)
families = ['dflash_mse100_20260914', 'dflash_mse50_20260914']
candidates = [p for f in families for p in (root/'experiments'/f/'paired').glob('*') if p.is_dir() and not p.is_symlink()]
report = dict(node=socket.gethostname(), timestamp=time.time(), candidates=[])
expansion = root/'experiments/paper_expansion_20260919'
texts = []
for p in expansion.rglob('*'):
    if p.is_file() and p.suffix in {'.py','.sh','.sbatch','.json','.jsonl'}:
        texts.append(p)
links = []
for base, dirs, files in os.walk(root, followlinks=False):
    for name in dirs + files:
        p = Path(base)/name
        if p.is_symlink():
            try: links.append((str(p), str(p.resolve())))
            except (OSError, RuntimeError): pass
    dirs[:] = [n for n in dirs if not (Path(base)/n).is_symlink()]

for folder in candidates:
    rel = str(folder.relative_to(root))
    # Include the parent paired directory and experiment family to catch constructed paths.
    needle = folder.parts[-3]
    hits=[]
    for p in texts:
        try:
            with p.open('r', errors='replace') as f:
                carry=''
                while chunk := f.read(1024*1024):
                    chunk=carry+chunk
                    if needle in chunk:
                        hits.append(str(p.relative_to(root)));break
                    carry=chunk[-len(needle):]
        except FileNotFoundError: pass  # live atomically replaced output
    link_hits=[a for a,b in links if b==str(folder) or b.startswith(str(folder)+'/')]
    live=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid(): continue
            cmd=(proc/'cmdline').read_bytes().decode(errors='replace').replace('\0',' ')
            if needle in cmd: live.append(dict(pid=proc.name,kind='command',value=cmd))
            for fd in (proc/'fd').iterdir():
                try:
                    dest=os.readlink(fd)
                    if str(folder) in dest:live.append(dict(pid=proc.name,kind='fd',value=dest))
                except OSError: pass
            maps=(proc/'maps').read_text()
            if str(folder) in maps:live.append(dict(pid=proc.name,kind='mmap'))
        except (OSError,PermissionError):pass
    item=dict(path=rel,expansion_family_references=hits,symlink_references=link_hits,live_references=live,files=[],rows=0,errors=[])
    source_cache={}
    for p in sorted(folder.glob('*.pt')):
        try:
            assert not p.is_symlink() and p.stat().st_uid==os.getuid()
            shard=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
            meta=[]
            for r in shard['rows']:
                assert set(['adapted','base','source','source_row','token_hash']).issubset(r)
                src=root/r['source'];assert src.exists() and not src.is_relative_to(folder)
                if str(src) not in source_cache:
                    source_cache.clear()
                    source_cache[str(src)]=torch.load(src,weights_only=True,mmap=True,map_location='cpu')
                original=source_cache[str(src)]['rows'][r['source_row']]
                assert hashlib.sha256(str(original['full_ids']).encode()).hexdigest()==r['token_hash']
                assert len(original['full_ids'])==r['prompt_length']+r['response_length']
                assert r['adapted'].shape==r['base'].shape
                meta.append({k:v for k,v in r.items() if not isinstance(v,torch.Tensor)})
                item['rows']+=1
            st=p.stat()
            item['files'].append(dict(path=str(p.relative_to(root)),size=st.st_size,blocks=st.st_blocks,inode=st.st_ino,mtime_ns=st.st_mtime_ns,rows=meta))
        except Exception as e:item['errors'].append(dict(path=str(p),error=repr(e)))
    item['allocated_bytes']=sum(f['blocks']*512 for f in item['files'])
    item['eligible']=bool(item['files']) and not (hits or link_hits or live or item['errors'])
    report['candidates'].append(item)
    print(json.dumps({k:v for k,v in item.items() if k!='files'}),flush=True)
(out/(report['node']+'_audit.json')).write_text(json.dumps(report,indent=2)+'\n')
