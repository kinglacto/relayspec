"""Math causal controls; each stage is gated, resumable and cap-accounted."""
from common import *
from launch import EXTRA,SAFE,fetch_many
import control as s
NEW=[('adapted','fusion_r2'),('base','fusion_r2'),('base','fusion_r56'),('base','draft_r3')]
def audit(tag,count):
 parent=R.parent/'dflash_lora_rank_20260907';result={}
 for target in ['base','adapted']:
  refs=[x for p in (parent/f'measurements/confirmation_{target}_full_ar').glob('ar_part*.json') for x in json.loads(p.read_text())['rows']];assert len(refs)==128
  ref={x['group_id']:x for x in refs}
  for trained,kind in NEW:
   d=json.loads((R/f'measurements/{tag}_{target}_{trained}_{kind}/mapped.json').read_text());assert d['complete'] and len(d['rows'])==count
   bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
   result[f'{target}_{trained}_{kind}']={'exact':count-len(bad),'differences':bad}
 put(R/f'validation/{tag}_tokens.json',result);assert all(not d['differences'] for d in result.values())
def main():
 assert json.loads((R/'validation/data_release.json').read_text())['passed']
 s.tasks([s.shell(f'generate_base_{i}',f'python generate.py --tag base --worker {i} --workers 4',SAFE) for i in range(4)],minutes=20)
 s.tasks([s.shell(f'capture_base_{i}',f'python capture.py --tag base --worker {i} --workers 4',SAFE) for i in range(4)],minutes=15)
 s.tasks([s.shell('audit_base','python audit_data.py',EXTRA)],minutes=5)
 assert fetch_many(['validation/base_data.json'])['validation/base_data.json']['passed']
 s.tasks([s.shell('fit_base_'+k,f'torchrun --standalone --nproc_per_node=2 train.py --kind {k} --tag base --output-tag base --epochs 3',EXTRA) for k in ['fusion_r2','fusion_r56','draft_r3']],gpus=2,minutes=15)
 fetch_many([f'modules/base/{k}/summary.json' for k in ['fusion_r2','fusion_r56','draft_r3']])
 for tag,count in [('fitcheck',8),('mathfull',128)]:
  s.tasks([s.shell(f'{tag}_{target}_{trained}_{kind}',f'python evaluate.py --variant {kind} --target {target} --model-tag {trained} --output-tag {tag} --count {count}',SAFE) for target in ['base','adapted'] for trained,kind in NEW],minutes=12)
  fetch_many([f'measurements/{tag}_{target}_{trained}_{kind}/mapped.json' for target in ['base','adapted'] for trained,kind in NEW]);audit(tag,count)
 import report_math
 report_math.main();s.c.state('math_controls_complete_exact128')
if __name__=='__main__':
 try:main()
 except Exception as e:s.c.state('stopped '+repr(e));raise
