from contract import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();folder=run(a.pair)/('preflight_standalone' if a.preflight else 'standalone');issues=[]
for t in TASKS:
 ref=read(folder/f'ar_{t}.json');expected={r['id']:r for r in ref['rows']}
 for m in methods(a.pair):
  d=read(folder/f'{m}_{t}.json');rr=d['rows'];bad=[r['id'] for r in rr if r['id'] not in expected or any(r[k]!=expected[r['id']][k] for k in ['input_ids','output_ids','cap'])]
  if bad or len(rr)!=(8 if a.preflight else 128) or not d['complete'] or d['fingerprint']!=fingerprint(a.pair):issues.append(dict(task=t,method=m,bad=bad))
if a.preflight:record(a.pair,'standalone',not issues,issues=issues)
else:put(run(a.pair)/'standalone_audit.json',dict(passed=not issues,issues=issues))
print('PASS' if not issues else 'Review all output disagreements',issues)
raise SystemExit(bool(issues))
