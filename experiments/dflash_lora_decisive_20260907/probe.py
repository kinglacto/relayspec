from common import *
from launch import EXTRA,SAFE,fetch_many
import control as s
stages=[s.shell('base_rollout_probe','python generate.py --tag check_base --count 32',SAFE)]
for target in ['base','adapted']:
 for kind in ['fusion_r2','fusion_r56','draft_r3']:
  stages.append(s.shell('probe_'+target+'_'+kind,f'python evaluate.py --variant {kind} --target {target} --model-tag check_r3 --output-tag check --count 8',SAFE))
s.tasks(stages,minutes=10)
paths=['rollouts/check_base/00000.json']+[f'measurements/check_{t}_check_r3_{k}/mapped.json' for t in ['base','adapted'] for k in ['fusion_r2','fusion_r56','draft_r3']]
fetch_many(paths)
s.c.state('token_and_rollout_probe_pending_manual_audit')
