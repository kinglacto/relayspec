from common import *
import torch,sys
if len(sys.argv)==1:
 s=torch.load(R/'features/check/00000.pt',weights_only=True,mmap=True)
 s['rows']=s['rows'][:6];s['features']=s['features'][:6]
 p=R/'features/check_tail/00000.pt';p.parent.mkdir(parents=True,exist_ok=True);torch.save(s,p)
else:
 p=R/'modules/gate_tail/seen_6/checkpoint.pt';s=torch.load(p,weights_only=False,map_location='cpu')
 assert s['processed_examples']==6 and s['step']==1 and s['optimizer']['state']
 assert all(torch.isfinite(v).all() for v in s['parameters'].values())
 put(R/'validation/tail.json',{'passed':True,'actual_ddp_global_examples':6,'steps':1,'snapshot_examples':6})
 print('TAIL_GATE_PASS')
