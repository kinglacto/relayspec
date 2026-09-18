"""Execute one prepared task inside a user-authorized allocation; dry run by default."""
from pathlib import Path
import argparse,json,os,subprocess,shlex,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--phase',choices=['gate','full'],default='gate');p.add_argument('--execute',action='store_true');a=p.parse_args()
x=next(t for t in json.loads((R/'setup/launch_plan.json').read_text())['tasks'] if t['id']==a.task);platform=json.loads((R/'setup/platforms.json').read_text())[x['platform']]
cmd=x[a.phase];env={**os.environ,**x.get('env',{})};runtime='python_vllm' if x['kind']=='deployment' else 'python_eagle' if x['method'].startswith('eagle') else 'python_dflash';env['PYTHON_BIN']=platform[runtime] or 'UNRESOLVED_PYTHON'
print(json.dumps({'command':cmd,'runtime':env['PYTHON_BIN'],'unresolved':x['unresolved'],'execute':a.execute},indent=2))
if not a.execute:raise SystemExit(0)
assert not x.get('deferred_by_user') and not x.get('cancelled_by_user'), 'Task deferred/cancelled by user'; assert not x['unresolved'],x['unresolved'];assert platform[runtime],runtime
if a.phase=='full':
 audit=json.loads((R/'validation'/f'{a.task}.json').read_text());assert audit['passed'] and audit['task']==a.task and audit['command_sha256']==hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest(),'Missing/current gate audit'
# Must already be in an allocation on Slurm; this script cannot allocate extra GPUs.
if platform['scheduler']=='slurm':assert os.environ.get('SLURM_JOB_ID'),'Run inside the approved Slurm allocation'
for k in ['SD_MODEL_CONFIG','SD_BATCH_BANK']:
 if k in env:env[k]=str(ROOT/env[k])
subprocess.run(cmd,cwd=ROOT,env=env,check=True)
