"""Release the approved bounded diagnostic after recorded implementation checks."""
import json,subprocess
import control_r2 as s
from common import R,OLD,put,sha
from launch_r2 import main
def run():
 for name in ['training_check.json','capture_audit.json','boundary_check.json']:
  assert json.loads((R/'validation'/name).read_text())['passed']
 gate=json.loads((R/'validation/check_native_tokens.json').read_text())
 assert all(x['exact']==x['total']==8 and not x['differences'] for x in gate.values())
 put(R/'validation/release.json',{'passed':True,'manually_audited':True,'audit':'Mask matches independently enumerated context/block edges; future-feature perturbation has no effect. Anchor embedding and same-position labels checked. Real gradients, frozen parameters, loss decrease and BF16 export tolerance checked. Short/EOS and max-length-capped cases pass. Both exported DDP test variants reproduce prior AR8/8. Native feature capture replaces the older compiled capture; numerical differences from old sparse features retained in capture audit, not treated as identical tensors.','upstream_revision':'953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef','source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
 s.c.state('capturing_dense_adapted_features');main('capture')
 j=s.access()
 try:
  text=s.c.remote("from pathlib import Path\nimport json\np=Path('features/full');files=sorted(p.glob('*.pt'));assert len(files)==128;meta=[json.loads(x.with_suffix('.json').read_text()) for x in files];print(json.dumps({'shards':len(files),'bytes':sum(x['bytes'] for x in meta),'sum_shard_seconds':sum(x['seconds'] for x in meta)}))")
 finally:s.c.ssh('scancel '+j)
 put(R/'results/capture_manifest.json',json.loads(text))
 s.c.state('training_mapper_and_draft_lora');main('train')
 s.c.state('evaluating_final_checkpoints');main('eval')
 import report
 report.main();s.c.state('complete_exact128')
if __name__=='__main__':
 try:run()
 except Exception as e:s.c.state('stopped: '+repr(e));raise
