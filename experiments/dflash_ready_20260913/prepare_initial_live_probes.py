from pathlib import Path
import json,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
probes=json.loads((R/'setup/probe_tasks.json').read_text())['tasks'];plan=json.loads((R/'setup/launch_plan.json').read_text())
for d in ['math','kicad','nanocoder']:
 selected=[x for x in probes if x['domain']==d and x['stage']=='intervention'][:7]
 lines=['#!/bin/bash','set -euo pipefail','cd /tmp/yashas.kotre/spec_decode','export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2']
 for x in selected:
  cmd=x['export'];cmd[0]='/home/yashas.kotre/opsd/.venv/bin/python';lines.append(shlex.join(cmd))
  task='probe_'+x['name']
  if not any(t['id']==task for t in plan['tasks']):plan['tasks'].append(dict(id=task,platform='l40s',size='qwen4b',domain=d,point=5,method='probe',kind='standalone',gate=x['gate'],full=x['full'],unresolved=[]))
 (R/f'setup/export_initial_{d}.sh').write_text('\n'.join(lines)+'\n')
(R/'setup/launch_plan.json').write_text(json.dumps(plan,indent=2))
