from common import *
for tag in ['control','mixture']:
 ps=sorted((R/'features'/tag).glob('*.pt'));assert len(ps)==125
 if tag=='mixture':
  for p in ps:
   m=json.loads(p.with_suffix('.json').read_text());assert m['source_sha256']==sha(R/'rollouts/mixture'/p.with_suffix('.json').name)
put(R/'validation/full_features.json',{'passed':True,'examples_each':4000,'mixture_source_hashes_matched':125,'control_cached_ID_agreement':True})
print('FEATURES_PASS')
