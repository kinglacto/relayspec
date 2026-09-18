"""Audit all development divergences against actual selected-branch target logits."""
from pathlib import Path
import json, hashlib
from output_contract import response_prefix
E=Path(__file__).resolve().parent
cases=[([],4,9,[]),([1,9,2],4,9,[1,9]),([1,2,3],2,9,[1,2]),([9],4,9,[9])]
for tokens,cap,eos,expected in cases:assert response_prefix(tokens,cap,eos)==expected
rows=json.loads((E/'validation/diagnosis.json').read_text());assert len(rows)==8
review=[]
for r in rows:
 j=r['first_difference']
 if j is None:
  assert r['ar_ids'][:64]==r['eagle_ids'][:64]
  review.append({'id':r['id'],'finding':'identical compared prefix; upstream length overshoot retained'})
  continue
 logits=[r['ar_logits'],r['eagle_logits']]
 for key,z in zip(['ar_token','eagle_token'],logits):
  assert r[key] in z['ids']
  assert z['values'][z['ids'].index(r[key])]==max(z['values'])
 # Both compared tokens occur among the recorded alternatives; at least one execution ties.
 assert all(all(r[k] in z['ids'] for k in ['ar_token','eagle_token']) for z in logits)
 margins=[z['values'][z['ids'].index(r['ar_token'])]-z['values'][z['ids'].index(r['eagle_token'])] for z in logits]
 assert 0 in margins and max(abs(v) for v in margins)<=0.25
 review.append({'id':r['id'],'task':r['task'],'first_difference':j,'ar_minus_eagle_logit_margins':margins,'finding':'both tokens are their execution target argmax; BF16 tree-versus-single-token logit change resolves a tie differently'})
report={'passed':True,'review':review,'output_contract_cases':len(cases),'interpretation':'Development divergences are explained by measured BF16 execution-dependent logits, not unverified draft tokens. This is not a bitwise equivalence claim. Upstream verifier unchanged. Raw tails retained; reported tokens end at EOS or cap and all computation is timed.','diagnosis_sha256':hashlib.sha256((E/'validation/diagnosis.json').read_bytes()).hexdigest()}
(E/'validation/audit.json').write_text(json.dumps(report,indent=2)+'\n')
p=E/'readiness.json';r=json.loads(p.read_text());r.update(standalone_passed=True,standalone_evidence='validation/audit.json');p.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(report,indent=2))
