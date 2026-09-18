"""Use training-only selected ranks; release GPU gates after CPU exports."""
from pathlib import Path
import json,shlex,subprocess,sys,copy
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
record=R/'setup/calibrated_probe_jobs.json';assert not record.exists();record.write_text('[]')
pp=R/'setup/probe_tasks.json';spec=json.loads(pp.read_text());lp=R/'setup/launch_plan.json';plan=json.loads(lp.read_text());groups=[]
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 cal=json.loads((R/f'results/{d}_rank_calibration.json').read_text());assert cal['split']=='train';base=next(t for t in spec['tasks'] if t.get('name')==d+'_0_full');new=[]
 for kind,rank in [('delta_rank',cal['selected_delta_rank']//2),('delta_rank',cal['selected_delta_rank']),('delta_rank',min(2560,cal['selected_delta_rank']*2)),('fusion_top',cal['selected_fusion_rank']),('fusion_complement',cal['selected_fusion_rank']),('shift_top',cal['selected_shift_rank']),('shift_complement',cal['selected_shift_rank']),('output_scale',2)]:
  t=copy.deepcopy(base);name=f'{d}_cal_{kind}_{rank}';t['name']=name;t['options']={'alpha':2} if kind=='output_scale' else {'rank':rank};t['calibration']=f'results/{d}_rank_calibration.json';cmd=t['export'];cmd[cmd.index('--kind')+1]=kind;cmd[cmd.index('--out')+1]=f'experiments/dflash_ready_20260913/exports/{name}';cmd+=['--alpha' if kind=='output_scale' else '--rank',str(rank)]
  if kind.startswith('shift_'):cmd+=['--projector',cal['projectors']]
  for phase in ['gate','full']:
   t[phase][t[phase].index('--suite')+1]=name;t[phase][t[phase].index('--probe-export')+1]=f'experiments/dflash_ready_20260913/exports/{name}'
  spec['tasks'].append(t);new.append(t);plan['tasks'].append(dict(id='probe_'+name,platform='l40s',size='qwen4b',domain=d,point=5,method='probe',kind='standalone',gate=t['gate'],full=t['full'],unresolved=[]))
 script=R/f'setup/export_calibrated_{d}.sh';lines=['#!/bin/bash','set -euo pipefail','cd /tmp/yashas.kotre/spec_decode','export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2']
 for t in new:
  cmd=list(t['export']);cmd[0]='/home/yashas.kotre/opsd/.venv/bin/python';lines.append(shlex.join(cmd))
 script.write_text('\n'.join(lines)+'\n');groups.append((d,node,new,script))
spec['status']='Partially executed; full release only after individual gates';pp.write_text(json.dumps(spec,indent=2));lp.write_text(json.dumps(plan,indent=2))
for d,node,new,script in groups:
 for f in [pp,lp,script,R.parent/'dflash_fivew_probes_20260912/probes.py']:
  subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/'+node+'/yashas.kotre/spec_decode/'+str(f.relative_to(root))],check=True)
 remote='/tmp/yashas.kotre/spec_decode/'+str(script.relative_to(root));jid=c.ssh(shlex.join(['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=2','--mem=16G','--time=30','--job-name=sd-export-calibrated-'+d,'--output='+remote+'-%j.log','--wrap','bash '+remote])).strip().split(';')[0];assert jid.isdigit()
 jobs=json.loads(record.read_text());jobs.append(dict(domain=d,node=node,export_job=jid,tasks=[t['name'] for t in new]));record.write_text(json.dumps(jobs,indent=2))
 for t in new:subprocess.run(['python3',str(R/'launch_gate.py'),'probe_'+t['name'],'--node',node,'--after',jid,'--minutes','30'],check=True)
