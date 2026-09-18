"""Repeat already validated rank interventions with controls on one allocation."""
from pathlib import Path
import argparse, json, os, subprocess

R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--domain',choices=['math','nanocoder'],required=True)
a=p.parse_args();d=a.domain
tasks=json.loads((R/'setup/probe_tasks.json').read_text())['tasks']
names=[d+'_1_native',d+'_0_full']+[d+'_cal_delta_rank_'+str(r) for r in ([128,256] if d=='math' else [256,512])]
for repeat in range(2):
    for name in names if repeat==0 else names[::-1]:
        t=next(t for t in tasks if t.get('name')==name)
        cmd=list(t['full']);suite=f'{d}_repeat{repeat}_{name}'
        cmd[cmd.index('--suite')+1]=suite
        existing=R/f'measurements/{d}_bfloat16_full_{suite}_part0.json'
        if existing.exists() and json.loads(existing.read_text()).get('complete'):
            continue
        subprocess.run(cmd,cwd=R.parents[1],env=os.environ,check=True)
