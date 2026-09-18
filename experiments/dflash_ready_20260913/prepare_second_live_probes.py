"""Prepare leave-one-out, norm-hook, strength and bank-swap gates; no full auto-release."""
from pathlib import Path
import json,shlex,sys,subprocess
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
plan_path=R/'setup/launch_plan.json';plan=json.loads(plan_path.read_text());probes=json.loads((R/'setup/probe_tasks.json').read_text())['tasks'];jobs=[]
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 selected=[x for x in probes if x['domain']==d and x['stage']=='intervention'][7:21]
 lines=['#!/bin/bash','set -euo pipefail','cd /tmp/yashas.kotre/spec_decode','export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2']
 for x in selected:
  cmd=list(x['export']);cmd[0]='/home/yashas.kotre/opsd/.venv/bin/python';lines.append(shlex.join(cmd))
  task='probe_'+x['name']
  if not any(t['id']==task for t in plan['tasks']):plan['tasks'].append(dict(id=task,platform='l40s',size='qwen4b',domain=d,point=5,method='probe',kind='standalone',gate=x['gate'],full=x['full'],unresolved=[]))
 script=R/f'setup/export_second_{d}.sh';script.write_text('\n'.join(lines)+'\n');jobs.append((d,node,script,selected))
plan_path.write_text(json.dumps(plan,indent=2))
if '--launch' not in sys.argv:raise SystemExit(0)
record=R/'setup/second_probe_jobs.json';assert not record.exists(),'Already submitted; inspect records before retry'
record.write_text('[]')
for d,node,script,selected in jobs:
 for f in [plan_path,script]:subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/'+node+'/yashas.kotre/spec_decode/'+str(f.relative_to(ROOT))],check=True)
 remote='/tmp/yashas.kotre/spec_decode/'+str(script.relative_to(ROOT))
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=2','--mem=16G','--time=30','--job-name=sd-export-second-'+d,'--output='+remote+'-%j.log','--wrap','bash '+remote]
 jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit();v=json.loads(record.read_text());v.append(dict(domain=d,node=node,export_job=jid,tasks=[x['name'] for x in selected]));record.write_text(json.dumps(v,indent=2))
 for x in selected:subprocess.run(['python3',str(R/'launch_gate.py'),'probe_'+x['name'],'--node',node,'--after',jid,'--minutes','15'],check=True)
