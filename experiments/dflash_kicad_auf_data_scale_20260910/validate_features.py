from common import *
import torch
old=R.parent/'dflash_kicad_mapping_20260908/features/full/00000.pt'
a=torch.load(old,weights_only=True,mmap=True);b=torch.load(R/'features/check/00000.pt',weights_only=True,mmap=True)
assert [x['group_id'] for x in a['rows']]==[x['group_id'] for x in b['rows']]
assert all(torch.equal(x,y) for x,y in zip(a['features'],b['features']))
c=torch.load(R/'features/check_extra/00000.pt',weights_only=True,mmap=True)
assert {x['finish_reason'] for x in c['rows']}=={'length','stop'}
for x,h in zip(c['rows'],c['features']):assert h.shape==(len(x['full_ids']),12800) and torch.isfinite(h).all()
put(R/'validation/features.json',{'passed':True,'reference_bitwise_equal_rows':len(a['rows']),'extra_ids':[x['group_id'] for x in c['rows']],'types':['stop','length','longest'],'source_sha256':{n:sha(R/n) for n in ['capture.py','capture_target.py']}})
print('FEATURE_GATE_PASS')
