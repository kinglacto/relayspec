"""Audit, then explicitly delete only approved E2 LoRA feature tensors."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import socket
import time

ROOT = Path('/tmp/yashas.kotre/spec_decode')
OUT = ROOT/'maintenance/cache_cleanup_20260921'
P = ROOT/'experiments/paper_expansion_20260919'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def live_check(folders):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            command = (proc/'cmdline').read_bytes().decode(errors='replace')
            maps = (proc/'maps').read_text()
            for folder in folders:
                assert str(folder) not in command and str(folder) not in maps, ('Live reference',proc.name,folder)
            for fd in (proc/'fd').iterdir():
                try:
                    dest = os.readlink(fd)
                except OSError:
                    continue
                assert not any(dest.startswith(str(f)+'/') for f in folders), ('Open feature',proc.name,dest)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delete', action='store_true')
    a = ap.parse_args()
    node = socket.gethostname()
    assert node in ['node08','node09']
    candidates = [json.loads(line) for line in (OUT/'e2_lora_feature_candidates.jsonl').read_text().splitlines()]
    candidates = [c for c in candidates if c['node']==node]
    folders = []
    for c in candidates:
        folder = ROOT/Path(c['folder']).relative_to('/scratch/'+node+'/yashas.kotre/spec_decode')
        assert folder.parent.parent.parent == P/'collection'
        assert folder.parent.parent.name in ['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca']
        assert folder.name=='features' and not folder.is_symlink()
        folders.append(folder)
    live_check(folders)
    audit_path = OUT/(node+'_e2_lora_audit.json.gz')
    if not a.delete:
        import torch
        torch.set_num_threads(1)
        rows=[]
        for c,folder in zip(candidates,folders):
            summary=json.loads((folder.parent/'capture_summary.json').read_text())
            assert summary['complete'] and not summary['preflight']
            files=sorted(folder.glob('*.pt'))
            assert len(files)==c['feature_files']==c['rollouts']==summary['records']
            for file in files:
                st=file.lstat()
                assert st.st_uid==os.getuid() and not file.is_symlink()
                payload=torch.load(file,weights_only=True,mmap=True,map_location='cpu')
                assert len(payload['rows'])==len(payload['features'])==1
                row=payload['rows'][0]
                rid=hashlib.sha256(json.dumps(row['group_id'],sort_keys=True).encode()).hexdigest()
                raw=folder.parent/'rollouts'/(rid+'.json')
                original=json.loads(raw.read_text())
                assert original['id']==row['group_id'] and original['contract']==payload['fingerprint']==summary['contract']
                for name in ['prompt_token_ids','output_ids','full_ids']:
                    assert original[name]==row[name], (file,name)
                assert row['full_ids']==row['prompt_token_ids']+row['output_ids']
                assert payload['features'][0].shape[0]==len(row['full_ids'])
                rows.append(dict(path=str(file.relative_to(ROOT)),inode=st.st_ino,size=st.st_size,
                                 blocks=st.st_blocks,mtime_ns=st.st_mtime_ns,source=str(raw.relative_to(ROOT)),
                                 source_sha=sha(raw),id=row['group_id'],shape=list(payload['features'][0].shape),
                                 fingerprint=payload['fingerprint']))
                del payload
            print('audited',folder.parent.parent.name,len(files),flush=True)
        live_check(folders)
        report=dict(passed=True,node=node,timestamp=time.time(),folders=[str(f.relative_to(ROOT)) for f in folders],
                    rows=rows,allocated_bytes=sum(r['blocks']*512 for r in rows))
        with gzip.open(audit_path,'wt') as stream:
            json.dump(report,stream)
        print('AUDIT_PASSED',len(rows),report['allocated_bytes'],flush=True)
        return
    approval=json.loads((OUT/'e2_lora_delete_release.json').read_text())
    assert approval['passed'] and approval['manual_audit'] and approval['audit_sha'][node]==sha(audit_path)
    with gzip.open(audit_path,'rt') as stream:
        report=json.load(stream)
    assert report['passed'] and report['node']==node
    assert report['folders']==[str(f.relative_to(ROOT)) for f in folders]
    for r in report['rows']:
        f=ROOT/r['path'];st=f.lstat()
        assert f.parent in folders and f.suffix=='.pt' and not f.is_symlink() and st.st_uid==os.getuid()
        assert (st.st_ino,st.st_size,st.st_mtime_ns)==(r['inode'],r['size'],r['mtime_ns'])
        assert sha(ROOT/r['source'])==r['source_sha']
    live_check(folders)
    receipt=dict(node=node,timestamp=time.time(),audit_sha=sha(audit_path),removed=[],allocated_bytes=0)
    dest=OUT/(node+'_e2_lora_deletion.json')
    try:
        for r in report['rows']:
            (ROOT/r['path']).unlink()
            receipt['removed'].append(r['path']);receipt['allocated_bytes']+=r['blocks']*512
        for folder in folders:
            assert not list(folder.glob('*.pt'))
            (folder/'CACHE_REMOVED.json').write_text(json.dumps(dict(reason='Completed E2 LoRA fitting; no remaining planned dependency. Original rollout tokens and all trained artifacts preserved.',audit=str(audit_path),timestamp=time.time()),indent=2)+'\n')
        receipt['complete']=True
    finally:
        dest.write_text(json.dumps(receipt,indent=2)+'\n')
    print('DELETED',len(receipt['removed']),receipt['allocated_bytes'],flush=True)


if __name__=='__main__':
    main()
