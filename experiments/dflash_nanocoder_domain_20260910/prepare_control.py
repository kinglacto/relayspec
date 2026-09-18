from common import *
import torch
old=R.parent/'dflash_nanocoder_objectives_20260909/features/expanded'
if not old.exists():old=R.parent/'dflash_nanocoder_scale_20260909/features/expanded'
assert old.exists()
expected=json.loads((R/'setup/control_train.json').read_text());ids=[]
for p in sorted(old.glob('*.pt'))[:125]:
 s=torch.load(p,weights_only=True,mmap=True);ids += [x['group_id'] for x in s['rows']]
 dst=R/'features/control'/p.name;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.symlink_to(p.resolve())
assert ids==[x['group_id'] for x in expected] and len(ids)==4000
p=R/'features/check/00000.pt';p.parent.mkdir(parents=True,exist_ok=True)
if not p.exists():p.symlink_to((old/'00000.pt').resolve())
put(R/'validation/control_reuse.json',{'passed':True,'examples':4000,'source':str(old),'response_cap':16384,'features':'dense five-layer BF16','order':'exact first4000 source IDs from prior expanded collection'})
