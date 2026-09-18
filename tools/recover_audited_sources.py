"""Preserve hash-pinned remote source revisions without overwriting active code."""
from pathlib import Path
import collections
import hashlib
import io
import json
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'maintenance/repository_cleanup_20260918'


def main():
    plan = json.loads((AUDIT/'remote_source_recovery_plan.json').read_text())
    groups = collections.defaultdict(list)
    for item in plan:
        groups[item['node']].append(item)
    receipts = []
    for node, items in groups.items():
        script = '''import io,json,sys,tarfile,hashlib
from pathlib import Path
root=Path(%r)
items=json.loads(%r)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 for item in items:
  rel=Path(item['path']);p=root/rel
  assert not rel.is_absolute() and '..' not in rel.parts
  assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
  raw=p.read_bytes()
  assert hashlib.sha256(raw).hexdigest()==item['sha256'],str(p)
  member=tarfile.TarInfo(str(rel));member.size=len(raw);member.mode=0o644
  archive.addfile(member,io.BytesIO(raw))
''' % (f'/scratch/{node}/yashas.kotre/spec_decode', json.dumps(items))
        result = subprocess.run(['ssh','-o','BatchMode=yes','yashas.kotre@turing.iiit.ac.in','python3 -'],
                                input=script.encode(),capture_output=True,check=True)
        expected = {x['path']:x for x in items}
        with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as archive:
            for member in archive:
                assert member.isfile() and member.name in expected
                raw = archive.extractfile(member).read()
                info = expected.pop(member.name)
                assert hashlib.sha256(raw).hexdigest()==info['sha256']
                target = AUDIT/'remote_sources'/node/member.name
                assert target.resolve().is_relative_to(AUDIT.resolve())
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():
                    assert target.read_bytes()==raw
                else:
                    target.write_bytes(raw)
                receipts.append(dict(info, saved_as=str(target.relative_to(ROOT))))
        assert not expected
        print(node,len(items),'source revisions preserved',flush=True)
    (AUDIT/'recovered_sources.json').write_text(json.dumps(receipts,indent=2)+'\n')


if __name__ == '__main__':
    main()
