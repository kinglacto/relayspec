"""Read-only post-cleanup usage. Preserve errors; never report unreadable as zero."""
import concurrent.futures
import datetime
import json
import os
import pwd
import subprocess
from pathlib import Path

user=pwd.getpwuid(os.getuid())
roots=[Path(user.pw_dir)]+[Path('/scratch')/f'node{i:02}'/user.pw_name for i in range(1,19)]

def measure(root):
    row=dict(root=str(root),measured_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        row['entries']=[p.name for p in root.iterdir()]
    except OSError as exc:
        row['error']=str(exc)
    if 'error' not in row:
        try:
            r=subprocess.run(['du','-x','-B1','--max-depth=1',str(root)],text=True,capture_output=True,timeout=60)
            row.update(du_status=r.returncode,du=r.stdout,du_errors=r.stderr)
            if r.returncode==0:
                row['own_allocated_bytes']=int(r.stdout.strip().splitlines()[-1].split('\t')[0])
        except subprocess.TimeoutExpired:row['du_error']='timeout'
    try:
        r=subprocess.run(['df','-B1','--output=source,size,used,avail,pcent,target',str(root)],text=True,capture_output=True,timeout=10)
        row.update(df_status=r.returncode,df=r.stdout,df_errors=r.stderr)
        if r.returncode==0:
            f=r.stdout.strip().splitlines()[-1].split()
            row.update(filesystem=f[0],filesystem_total_bytes=int(f[1]),filesystem_used_bytes=int(f[2]),filesystem_free_bytes=int(f[3]))
    except subprocess.TimeoutExpired:row['df_error']='timeout'
    return row

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(measure,roots):print(json.dumps(result),flush=True)

env=Path(user.pw_dir)/'opsd/.venv'
print(json.dumps(dict(environment=str(env),python_exists=(env/'bin/python').exists(),
                      torch_package_exists=bool(list(env.glob('lib/python*/site-packages/torch/__init__.py'))),
                      interpreter=str((env/'bin/python').resolve()))))
