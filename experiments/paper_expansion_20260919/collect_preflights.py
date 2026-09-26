"""Read-only remote collection of bounded validation evidence; never submit jobs."""
import subprocess, math
from common import *
from matrix import matrix

def main():
    host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
    code='''from pathlib import Path
import json
out={}
for node in ['node08','node09']:
 root=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/paper_expansion_20260919'
 for pattern in ['validation/campaign*.json','validation/export_audit*.json','preflight/*/summary.json','preflight_manifests/*.json']:
  for p in root.glob(pattern):out[node+'/'+str(p.relative_to(root))]=json.loads(p.read_text())
print(json.dumps(out))
'''
    result=subprocess.run(['ssh',host,'python3 -'],input=code,text=True,capture_output=True,timeout=45,check=True)
    data=json.loads(result.stdout);write(HERE/'validation/remote_snapshot.json',data)
    summaries={};audits={}
    for path,record in data.items():
        if path.endswith('/summary.json'):summaries[path.split('/')[-2]]=record
        if '/export_audit_' in path:
            for row in record['rows']:
                audits[row['run']]=dict(**row,job_id=record['job_id'])
    fits=[]
    for fit in matrix()['fits']:
        name=fit['id'];s=summaries.get(name);audit=audits.get(name)
        passed=bool(s and s['complete'] and s['preflight'] and s['updates']==2
                    and all(math.isfinite(r['loss']) for r in s['history'])
                    and audit and audit['passed'] and audit['contract']==s['contract'])
        fits.append(dict(id=name,passed=passed,status='passed_bounded_fit_and_export' if passed else 'incomplete',
                         summary=s,export_audit=audit,full_fit_released=False))
    solves=[]
    for pair in ['T1','T2','T4']:
        name=pair+'_weighted_ls';s=summaries.get(name);audit=audits.get(name)
        passed=bool(s and s['complete'] and s['preflight'] and audit and audit['passed'] and audit['contract']==s['contract'])
        solves.append(dict(id=name,passed=passed,summary=s,export_audit=audit,full_solve_released=False))
    status=dict(fits=fits,solves=solves,passed_fits=sum(r['passed'] for r in fits),
                passed_solves=sum(r['passed'] for r in solves),full_launch_authorized=False,
                scope='Two-step fits on 16 real cached questions within each locked subset; eight-record regression checks. '
                      'Does not certify full cache coverage, model quality, or new evaluation engines.',
                remaining=['Full selected-question cache binding and missing-record preparation',
                           'Independent evaluation/bridge/long-output preflight gates',
                           'Evaluations requiring full new checkpoints deferred until those dependencies exist'])
    write(HERE/'validation/preflight_status.json',status)
    print(f"Fit+export checks: {status['passed_fits']}/40; solves+exports: {status['passed_solves']}/3. Full launch disabled.")

if __name__=='__main__':main()
