"""Audit every fixed-prefix readout; retain source hashes for scale release."""
from pathlib import Path
import argparse, hashlib, json, math
import numpy as np
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
folder='results' if a.full else 'validation';expected=32 if a.full else 2
report={'passed':True,'scope':folder,'domains':{},'source_hashes':{}}
for domain in ['math','kicad']:
 path=R/folder/(domain+'.json');x=json.loads(path.read_text());assert x['passed'] and len(x['rows'])==expected
 report['source_hashes'][str(path.relative_to(R))]=hashlib.sha256(path.read_bytes()).hexdigest()
 seen=set();anchors=0
 for row in x['rows']:
  assert row['group_id'] not in seen;seen.add(row['group_id']);assert len(row['conditions'])==21
  native=row['conditions']['native']['anchors']
  assert all(math.isfinite(v) for v in row['geometry'].values() if isinstance(v,(int,float)))
  if not a.full:assert row['geometry']['jacobian_fd_relative_error']<1e-5
  for name,score in row['conditions'].items():
   assert len(score['anchors'])==len(native);ces=[]
   for base,z in zip(native,score['anchors']):
    for key in ['anchor','valid','label_ids']:assert z[key]==base[key],(domain,name,key)
    v=np.array(z['valid'],dtype=bool);c=np.array(z['correct'],dtype=bool)
    assert len(v)==15 and np.all(v[:-1]>=v[1:])
    assert np.array_equal(c,(np.array(z['prediction_ids'])==np.array(z['label_ids']))&v)
    assert np.array_equal(np.array(z['prefix_match']),np.cumprod(c))
    ce=np.array(z['ce']);assert np.isfinite(ce).all() and (ce>=0).all()
    assert np.isfinite(z['target_margin']).all();ces.extend(ce[v]);anchors+=1
   assert score['valid_tokens']==len(ces) and abs(score['loss']-np.mean(ces))<1e-5
 report['domains'][domain]={'prefixes':expected,'conditions':21,'audited_anchor_readouts':anchors,'all_readouts_consistent':True}
for p in [R/'probe.py',R/'probe_model.py',R/'setup/protocol.json']:
 report['source_hashes'][str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
(R/'validation'/('full_readout_audit.json' if a.full else 'readout_audit.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
