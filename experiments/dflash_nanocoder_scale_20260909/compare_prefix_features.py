"""Check that longer continuations preserve every previously cached prefix feature."""
import os
os.environ['OMP_NUM_THREADS']='1'
from common import *
import torch,time
O=R.parent/'dflash_nanocoder_20260909';records=[];t=time.perf_counter()
for oldpath in sorted((O/'features/full').glob('*.pt')):
 newpath=R/'features/expanded'/oldpath.name
 if os.path.samefile(oldpath,newpath):records.append({'shard':oldpath.name,'hardlink_identical':True});continue
 old=torch.load(oldpath,weights_only=True,mmap=True);new=torch.load(newpath,weights_only=True,mmap=True)
 assert len(old['rows'])==len(new['rows'])
 for a,b,h,k in zip(old['rows'],new['rows'],old['features'],new['features']):
  assert a['group_id']==b['group_id'] and b['full_ids'][:len(a['full_ids'])]==a['full_ids']
  assert torch.equal(h,k[:len(a['full_ids'])]),'Cached prefix features changed: '+a['group_id']
 records.append({'shard':oldpath.name,'hardlink_identical':False,'all_prefix_features_exact':True})
put(R/'validation/prefix_feature_comparison.json',{'passed':True,'original_examples':4096,'shards':records,'seconds':time.perf_counter()-t});print('ALL4096_PREFIX_FEATURES_EXACT',time.perf_counter()-t)
