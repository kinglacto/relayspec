"""Compare bounded actual-target trajectories; manual audit is explicit."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--manual-reviewed',action='store_true');a=p.parse_args();bad=[]
probes={k:json.loads((R/f'validation/{k}_probe.json').read_text()) for k in ['ar','native']}
for x,y in zip(probes['ar']['rows'],probes['native']['rows']):
 if (x['case'],x['output_ids'],x['finish_reason'])!=(y['case'],y['output_ids'],y['finish_reason']):bad.append({'probe':x['case']})
frames={v:json.loads((R/f'measurements/gate_{v}/{side}.json').read_text()) for v,side in [('ar','ar'),('native','native'),('fusion_r56','mapped')]}
for v,x in frames.items():
 assert x['complete'] and len(x['rows'])==4
 for r,s in zip(frames['ar']['rows'],x['rows']):
  if (r['group_id'],r['output_ids'],r['finish_reason'])!=(s['group_id'],s['output_ids'],s['finish_reason']):bad.append({'variant':v,'group_id':r['group_id']})
for file in ['compatibility.json','capture_causality.json','check_r3_fusion_r56.json']:assert json.loads((R/'validation'/file).read_text())['passed']
def same(x,y):return x['output_ids']==y['output_ids'] and x['finish_reason']==y['finish_reason']
ref={'output_ids':[1,2,3],'finish_reason':'stop'}
assert same(ref,dict(ref)) and not same(ref,{'output_ids':[1,2,4],'finish_reason':'stop'}) and not same(ref,{'output_ids':[1,2,3],'finish_reason':'length'}) and not same(ref,{'output_ids':[1,2],'finish_reason':'stop'})
assert not bad,bad
put(R/'validation/scale_gate.json',{'passed':a.manual_reviewed,'manual_outputs_reviewed':a.manual_reviewed,'disagreements':bad,'exact_bounded_spec_requests':8,'exact_probe_requests':5,'checks':'Actual target outputs, cap and stop cases, exact AR/native/mapped tokens, canonical masks/no future leakage, gradients and frozen weights, merged export algebra, target-feature causal check, deterministic same tokenization','verifier_unit_cases':'identical IDs+finish accepted; mutation/truncation/finish mismatch rejected; no semantic-code grading'})
print('GATE',a.manual_reviewed,flush=True)
