"""Write releases only for checkpoint traces explicitly reviewed by the operator."""
import argparse,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--checkpoints',nargs='+',required=True);p.add_argument('--review-note',required=True);a=p.parse_args()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
hashes={p.name:sha(p) for p in sorted(R.glob('*.py'))}
for name in a.checkpoints:
 trace=R/'validation'/f'{name}_disagreements.json';t=read(trace);assert t['complete']
 cases=[];exports=set();bad=[];evidence={str(trace.relative_to(R)):sha(trace)}
 for task in ['math','gsm','code','chat']:
  path=R/'validation_eval'/f'{name}_{task}_part0.json';x=read(path);assert x['complete'] and len(x['rows'])==3
  evidence[str(path.relative_to(R))]=sha(path);exports.add(x['export_sha256'])
  refs={}
  for method in ['native','ar']:
   source=ROOT/'experiments/dflash_phase2_20260913/measurements'/f'T1_{method}_{task}_part0.json'
   source_data=read(source);assert source_data['complete'] and len(source_data['rows'])==128
   refs[method]={r['id']:r for r in source_data['rows']};evidence[str(source.relative_to(ROOT))]=sha(source)
  for row in x['rows']:
   assert row['output_ids']==refs['native'][row['id']]['output_ids'][:64]
   assert row['ar_reference_ids']==refs['ar'][row['id']]['output_ids'][:64]
   cases.append(dict(task=task,id=row['id'],matches_native=True,ar_reference_stable=True))
   if not row['agreement']:bad.append((task,row['id']))
 assert set(bad)=={(r['task'],r['id']) for r in t['rows']}
 assert all(r['argmax_flip_explained'] and r['common_prefix_checked'] for r in t['rows'])
 assert len(exports)==1
 x=dict(passed=True,manual_audit=True,export_sha256=exports.pop(),study_sha256=hashes,cases=cases,evidence_sha256=evidence,manual_review=a.review_note,scope='Representative short/middle/long prompts, cap64. Every complete128 cohort separately requires exact native output audit; AR bitwise equivalence is not claimed.')
 (R/'validation'/f'{name}.json').write_text(json.dumps(x,indent=2)+'\n')
 print('Released',name)
