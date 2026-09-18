"""Run only bounded second-domain probes after the math submitter has finished."""
from common import *
from launch import SAFE,fetch_many
import control as s
import time
while True:
 state=json.loads((R/'state.json').read_text()) if (R/'state.json').exists() else {}
 if state.get('phase')=='math_controls_complete_exact128':break
 if state.get('phase','').startswith('stopped'):raise RuntimeError(state)
 time.sleep(20)
assert json.loads((R/'validation/subtitle_weights.json').read_text())['passed']
stages=[s.shell('subtitle_probe_'+target+'_'+variant,f'python subtitle_probe.py --target {target} --variant {variant}',SAFE) for target in ['base','subtitle'] for variant in ['ar','original']]
s.tasks(stages,minutes=12)
fetch_many([f'measurements/subtitlecheck_{target}_{variant}/{side}.json' for target in ['base','subtitle'] for variant,side in [('ar','ar'),('original','native')]])
checks={}
for target in ['base','subtitle']:
 ar=json.loads((R/f'measurements/subtitlecheck_{target}_ar/ar.json').read_text())['rows'];spec=json.loads((R/f'measurements/subtitlecheck_{target}_original/native.json').read_text())['rows']
 ref={x['group_id']:x for x in ar};bad=[x['group_id'] for x in spec if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
 checks[target]={'count':len(spec),'differences':bad};assert len(ar)==len(spec)==8
put(R/'validation/subtitle_tokens.json',checks)
s.c.state('subtitle_probe_pending_manual_review' if all(not x['differences'] for x in checks.values()) else 'stopped subtitle token disagreement')
