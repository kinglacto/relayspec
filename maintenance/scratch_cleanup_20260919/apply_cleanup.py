"""Apply only the reviewed explicit manifest; never follow directory symlinks.

Run on the Turing login host, with paths restricted to the invoking user's home
and their /scratch/nodeXX directory. No Slurm submission or cancellation.
"""
import argparse
import datetime
import json
import os
import pwd
import shutil
import subprocess
import time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--out',required=True)
a=p.parse_args();plan=json.loads(Path(a.plan).read_text());out=Path(a.out)
user=pwd.getpwuid(os.getuid());home=Path(user.pw_dir)
roots=[home]+[Path('/scratch')/f'node{i:02}'/user.pw_name for i in range(1,19)]
jobs=subprocess.check_output(['squeue','-h','-u',user.pw_name,'-o','%i|%T|%Z'],text=True).strip()
if jobs:raise RuntimeError('User jobs appeared after inventory; inspect their dependencies before deletion')
protected=[home/'spec_decode',home/'opsd/.venv',home/'.local',home/'.ssh',home/'.config']
protected += [root/'spec_decode' for root in roots[1:]]

def under(path,root):
    return path==root or root in path.parents

for entry in plan['items']:
    path=Path(entry['path'])
    assert path.is_absolute() and '..' not in path.parts
    assert any(under(path,root) and path!=root for root in roots)
    assert not any(under(path,r) or under(r,path) for r in protected),str(path)
    assert path.parent.resolve()==path.parent,'Parent symlink: '+str(path)
    if path.exists() or path.is_symlink():
        assert path.lstat().st_uid==os.getuid(),'Not owned by this user: '+str(path)

report=dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(),items=[],complete=False)
out.parent.mkdir(parents=True,exist_ok=True)
def save():
    temp=out.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(out)
save()
for entry in plan['items']:
    path=Path(entry['path']);result=dict(entry);started=time.monotonic()
    if not path.exists() and not path.is_symlink():
        result['status']='already_absent';report['items'].append(result);save();continue
    try:
        size=subprocess.run(['du','-sx','-B1','--',str(path)],text=True,capture_output=True,timeout=60)
        if size.returncode:raise RuntimeError(size.stderr)
        result['measured_allocated_bytes']=int(size.stdout.split()[0])
        # Do not recurse through a symlink even if its destination is a directory.
        if path.is_symlink() or not path.is_dir():path.unlink()
        else:shutil.rmtree(path)
        assert not path.exists() and not path.is_symlink()
        result['status']='deleted'
    except Exception as exc:
        result.update(status='error',error=str(exc))
    result['seconds']=time.monotonic()-started
    report['items'].append(result);save()
    print(json.dumps(dict(path=str(path),status=result['status'],bytes=result.get('measured_allocated_bytes'),error=result.get('error'))),flush=True)
report['complete']=True;report['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
print('FINISHED',len(report['items']),flush=True)
