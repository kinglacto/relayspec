"""Materialize point7/8 command manifests. Never submits or runs anything."""
from pathlib import Path
import json,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1];tasks=[]
for platform in ['l40s','a100','spark']:
 for size in ['qwen4b','qwen8b']:
  cfg=f'experiments/dflash_ready_20260913/setup/{size}.json'
  conf=json.loads((ROOT/cfg).read_text());domains=conf.get('deployment_domains',['math','kicad','nanocoder'])
  unresolved=[] if size=='qwen4b' else ['8B target-specific five-W fits and training provenance','8B GSM8K/CodeAlpaca data and router preparation']
  for d in domains:
   for method in ['ar','native','mapped','eagle3','eagle_ar']:
    prefix=['bash','experiments/dflash_ready_20260913/run.sh']
    if method.startswith('eagle'):cmd=prefix+['eagle','--config',cfg,'--domain',d,'--method',method]
    else:cmd=prefix+['dflash','--config',cfg,'--domain',d,'--methods',method,'--suite',f'{platform}_{size}_{method}']
    tasks.append(dict(id=f'{platform}_{size}_{d}_{method}',point=7 if platform=='l40s' and method.startswith('eagle') else 8,platform=platform,size=size,domain=d,method=method,kind='standalone',gate=cmd+['--phase','gate'],full=cmd+['--phase','full'],unresolved=unresolved))
  for policy,counts in [('oracle',[1,4,8,16,32]),('learned',[12])]:
   for clients in counts:
    for method in ['ar','native','mapped','eagle3']:
     tag=f'{platform}_{size}_{policy}_c{clients}_{method}'
     tasks.append(dict(id=tag,point=8,platform=platform,size=size,kind='deployment',method=method,policy=policy,clients=clients,env={'SD_MODEL_CONFIG':cfg,'SD_ROUTE_MODE':policy,'SD_BATCH_MODE':method,'SD_CONCURRENCY':str(clients),'SD_MAX_NUM_SEQS':'32' if policy=='oracle' else '12','SD_TRIAL':tag,'SD_BATCH_BANK':f'experiments/dflash_portable_deployment_20260913/setup/{size}_bank.pt'},gate=['bash','experiments/dflash_portable_deployment_20260913/run.sh','gate'],full=['bash','experiments/dflash_portable_deployment_20260913/run.sh','full'],unresolved=unresolved+(['EAGLE3 plus live target LoRA integration GPU gate'] if method=='eagle3' else [])))
(R/'setup/launch_plan.json').write_text(json.dumps({'status':'prepared, NOT launched','tasks':tasks},indent=2));print(len(tasks),'candidate standalone/deployment cells; blocked entries remain explicit')
platforms={'l40s':{'scheduler':'slurm','nodes':['node08','node09'],'project_root':'/tmp/yashas.kotre/spec_decode','python_dflash':'/home/yashas.kotre/opsd/.venv/bin/python','python_eagle':None,'python_vllm':'/home/yashas.kotre/opsd/.venv/bin/python'},'a100':{'scheduler':None,'nodes':[],'project_root':None,'python_dflash':None,'python_eagle':None,'python_vllm':None},'spark':{'scheduler':None,'nodes':[],'project_root':None,'python_dflash':None,'python_eagle':None,'python_vllm':None}}
p=R/'setup/platforms.json'
if not p.exists():p.write_text(json.dumps(platforms,indent=2))
