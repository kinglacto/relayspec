"""Audit completed native/mapped cells without asserting deferred AR parity."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'artifacts/T1'
rows=[]
for task in ['math','gsm','code','chat']:
 for clients in [1,8,16,32]:
  n,m=[json.loads((root/f'serving/{method}_{task}_c{clients}.json').read_text()) for method in ['native','mapped']]
  assert all(x['complete'] and x['timing_valid'] and x['jit_events']==0 and len(x['rows'])==128 for x in [n,m])
  assert n['fingerprint']==m['fingerprint']
  nr={r['id']:r for r in n['rows']};mr={r['id']:r for r in m['rows']};assert len(nr)==128 and nr.keys()==mr.keys()
  for key in nr:
   assert all(nr[key][f]==mr[key][f] for f in ['input_ids','output_ids','cap','finish_reason']), (task,clients,key)
  def tps(x):return sum(len(r['output_ids']) for r in x['rows'])/x['elapsed_seconds']
  def acc(x):return 1+x['counters']['num_accepted_tokens']/x['counters']['num_drafts']
  rows.append(dict(dataset=task,clients=clients,native_tps=tps(n),mapped_tps=tps(m),vs_native=tps(m)/tps(n),native_acceptance=acc(n),mapped_acceptance=acc(m),exact_matches=128))
(root/'non_ar_comparison.json').write_text(json.dumps(dict(ar_validation='deferred',completed_comparisons=len(rows),expected_comparisons=16,rows=rows),indent=2)+'\n')
for r in rows:print(f"| {r['dataset']} | {r['clients']} | {r['native_tps']:.2f} | {r['mapped_tps']:.2f} | {r['vs_native']:.4f}× | {r['native_acceptance']:.4f} | {r['mapped_acceptance']:.4f} | 128/128 |")
