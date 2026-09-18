"""Read scheduler handles and prerequisite artifacts; never infer liveness from claims."""
import json,subprocess,shlex
from pathlib import Path
R=Path(__file__).resolve().parent
code=r'''
from pathlib import Path
import json,subprocess
base=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_mse50_20260914')
stages=json.loads((base/'stages.json').read_text());states=[]
for s in stages:
 root=Path('/scratch')/s['node']/'yashas.kotre/spec_decode/experiments/dflash_mse50_20260914'
 q=root/'queue';name=s['id'];missing=[p for p in s.get('requires',[]) if not Path(p).exists()]
 if (q/(name+'.done')).exists():state='completed'
 elif (q/(name+'.failed')).exists():state='failed'
 elif (q/(name+'.claim')).exists():state='claimed; inspect scheduler'
 elif missing:state='awaiting prerequisites'
 else:state='ready; awaiting GPU capacity'
 states.append({'stage':name,'node':s['node'],'gpus':s['gpus'],'state':state,'missing':missing})
live=subprocess.check_output(['squeue','--steps','-j','33960,33961'],text=True)
progress={}
for node in ['node08','node09']:
 root=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_mse50_20260914'
 for pattern in ['cache/**/progress_*.json','paired/*/progress.json','modules/*/progress.json']:
  for p in root.glob(pattern):
   try:progress[node+'/'+str(p.relative_to(root))]=json.loads(p.read_text())
   except ValueError:pass
 for p in (root.parent/'dflash_phase2_20260913/runs').glob('*mse50*/progress.json'):
  try:progress[node+'/phase2/'+p.parent.name]=json.loads(p.read_text())
  except ValueError:pass
print(json.dumps({'scheduler':live,'stages':states,'progress':progress}))
'''
x=json.loads(subprocess.check_output(['ssh','yashas.kotre@turing.iiit.ac.in','python3 -c '+shlex.quote(code)],text=True))
(R/'results').mkdir(exist_ok=True);(R/'results/status.json').write_text(json.dumps(x,indent=2)+'\n')
print(x['scheduler'])
for p,v in x['progress'].items():print(p,v)
for state in sorted({s['state'] for s in x['stages']}):print(state,sum(s['state']==state for s in x['stages']))
