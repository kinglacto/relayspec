from common import *
from launch import SAFE,EXTRA,fetch_many
import control as s
ALL=['original','math_fusion','math_body','math_rank2','subtitle_fusion','subtitle_body','subtitle_rank2']
CONDITIONS=[('math','math',ALL),('subtitle','subtitle',ALL),('math','base',['original','math_fusion','subtitle_fusion']),('subtitle','base',['original','math_fusion','subtitle_fusion'])]
def ref_rows(w,t):
 if w=='math':
  p=R.parent/'dflash_lora_rank_20260907'/f'measurements/confirmation_{"adapted" if t=="math" else "base"}_full_ar'
  rows=[x for f in sorted(p.glob('ar_part*.json')) for x in json.loads(f.read_text())['rows']]
 else:rows=json.loads((R/f'measurements/full_subtitle_{t}_ar/ar.json').read_text())['rows']
 assert len(rows)==128;return {x['group_id']:x for x in rows}
def audit(tag,count):
 out={}
 for w,t,variants in CONDITIONS:
  refs=ref_rows(w,t)
  for v in variants:
   side='native' if v=='original' else 'mapped';p=R/f'measurements/{tag}_{w}_{t}_{v}/{side}.json';d=json.loads(p.read_text());assert d['complete'] and len(d['rows'])==count
   bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=refs[x['group_id']]['output_ids'] or x['finish_reason']!=refs[x['group_id']]['finish_reason']]
   assert len({x['group_id'] for x in d['rows']})==count
   out[f'{w}_{t}_{v}']={'exact':count-len(bad),'differences':bad}
 put(R/f'validation/{tag}_tokens.json',out);assert all(not x['differences'] for x in out.values())
def main():
 assert json.loads((R/'validation/release.json').read_text())['passed']
 s.c.state('collecting_subtitle_rollouts')
 s.tasks([s.shell('generate_'+str(i),f'python generate.py --tag full --worker {i} --workers 4',SAFE) for i in range(4)],minutes=20)
 s.c.state('capturing_subtitle_features')
 s.tasks([s.shell('capture_'+str(i),f'python capture.py --tag full --worker {i} --workers 4',SAFE) for i in range(4)],minutes=15)
 s.tasks([s.shell('audit_data','python audit_data.py',EXTRA)],minutes=5)
 assert fetch_many(['validation/full_data.json'])['validation/full_data.json']['passed']
 s.c.state('training_subtitle_adapters')
 s.tasks([s.shell('fit_'+k,f'torchrun --standalone --nproc_per_node=2 train.py --tag full --kind {k} --epochs 3',EXTRA) for k in ['fusion_r56','draft_r3']],gpus=2,minutes=15)
 fetch_many([f'modules/full/{k}/summary.json' for k in ['fusion_r56','draft_r3']])
 s.tasks([s.shell('compress','python compress.py',EXTRA)],minutes=5);fetch_many(['modules/full/fusion_svd2/summary.json'])
 s.c.state('subtitle_AR_controls')
 s.tasks([s.shell('ar_subtitle_'+t,f'python evaluate_r2.py --workload subtitle --target {t} --variant ar --tag full',SAFE) for t in ['base','subtitle']],minutes=12)
 fetch_many([f'measurements/full_subtitle_{t}_ar/ar.json' for t in ['base','subtitle']])
 for tag,count in [('fullcheck',8),('full',128)]:
  s.c.state('cross_workload_'+tag)
  s.tasks([s.shell(f'{tag}_{w}_{t}_{v}',f'python evaluate_r2.py --workload {w} --target {t} --variant {v} --tag {tag} --model-tag full --count {count}',SAFE) for w,t,vs in CONDITIONS for v in vs],minutes=12)
  fetch_many([f'measurements/{tag}_{w}_{t}_{v}/{"native" if v=="original" else "mapped"}.json' for w,t,vs in CONDITIONS for v in vs]);audit(tag,count)
 import report
 report.main();s.c.state('complete_cross_workload_exact128')
if __name__=='__main__':
 try:main()
 except Exception as e:s.c.state('stopped '+repr(e));raise
