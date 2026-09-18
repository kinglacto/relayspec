"""Resume the same pilot using four disjoint rollout/capture workers."""
import json,hashlib
from pathlib import Path
import sweep_r3 as s
R=Path(__file__).resolve().parent
if __name__=='__main__':
 gate=json.loads((R/'validation/math_training_gate.json').read_text());assert gate['passed']
 # Inference/training math is unchanged; only shard ownership differs in r3.
 for name,digest in gate['source_sha256'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
 s.c.state('math_four_gpu_rollouts')
 s.tasks([s.shell('math_generate_four_'+str(i),'python math_pipeline_r3.py generate --tag full --count 4096 --cap 4096 --workers 4 --worker '+str(i)) for i in range(4)])
 j=s.access()
 try:
  print(s.c.remote("""import json,hashlib
from pathlib import Path
from sampling import key
r=Path('.')
files=sorted((r/'rollouts/full').glob('*.json'));assert len(files)==128
index={};groups=[]
for p in files:
 data=json.loads(p.read_text())['rows'];assert len(data)==32
 for x in data:
  assert x['full_ids']==x['prompt_token_ids']+x['output_ids']
  index[key(x['full_ids'])]={'boundary':len(x['prompt_token_ids']),'group_id':x['group_id']};groups.append(x['group_id'])
assert len(groups)==len(set(groups))==4096
expected=json.loads((r/'setup/math_train.json').read_text());assert groups==[x['group_id'] for x in expected]
p=r/'setup/index_full.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(index));tmp.replace(p)
print('INDEX_COMPLETE',len(groups))
"""),flush=True)
 finally:s.c.ssh('scancel '+j)
 s.c.state('math_four_gpu_feature_capture')
 s.tasks([s.shell('math_capture_two_'+side+'_'+str(i),'SD_CAPTURE_INDEX='+s.REMOTE+'/setup/index_full.json python math_pipeline_r3.py capture --tag full --side '+side+' --workers 2 --worker '+str(i)) for side in ['base','adapted'] for i in range(2)])
 s.c.state('math_full_mapper_fit')
 s.tasks([s.shell('math_full_fit','python math_pipeline_r2.py fit --tag full')])
 s.fetch('modules/full/summary.json');s.c.state('math_training_complete_evaluation_pending')
