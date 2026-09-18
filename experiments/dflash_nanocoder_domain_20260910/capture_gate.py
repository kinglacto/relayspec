from common import *
import torch,sys
if len(sys.argv)==1:
 p=R/'rollouts/check_control/00000.json';p.parent.mkdir(parents=True,exist_ok=True)
 old=R.parent/'dflash_nanocoder_scale_20260909/rollouts/expanded/00000.json'
 if not p.exists():p.symlink_to(old.resolve())
else:
 a=torch.load(R/'features/control/00000.pt',weights_only=True,mmap=True);b=torch.load(R/'features/check_control/00000.pt',weights_only=True,mmap=True)
 assert [x['group_id'] for x in a['rows']]==[x['group_id'] for x in b['rows']]
 assert all(torch.equal(x,y) for x,y in zip(a['features'],b['features']))
 n=torch.load(R/'features/gate/00000.pt',weights_only=True,mmap=True)
 for row,h in zip(n['rows'],n['features']):assert h.shape==(len(row['full_ids']),12800) and torch.isfinite(h).all()
 put(R/'validation/capture.json',{'passed':True,'reference_bitwise_equal':32,'new_mixture_examples':len(n['rows']),'features':'five-layer dense BF16 adapted NanoCoder target'})
 print('CAPTURE_GATE_PASS')
