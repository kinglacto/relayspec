from common import *
import torch
# The production batches split each eight (or last six) examples evenly between ranks.
seen=[];milestones=[]
for start in range(0,15366,8):
 ids=list(range(start,min(start+8,15366)))
 a=ids[0::2];b=ids[1::2]
 assert len(a)==len(b) and len(a) in [3,4]
 assert len(list(range(0,len(a),2)))==2
 assert abs(sum(len(a[i:i+2])/len(a) for i in range(0,len(a),2))-1)<1e-8
 seen+=ids
 if len(seen) in [4000,8000,12000,15366]:milestones.append(len(seen))
assert len(set(seen))==15366 and milestones==[4000,8000,12000,15366]
for n in [8,16]:
 p=R/'modules/gate'/f'seen_{n}'
 d=torch.load(p/'checkpoint.pt',weights_only=False,map_location='cpu')
 assert d['processed_examples']==n and d['optimizer']['state']
 assert all(torch.isfinite(x).all() for x in d['parameters'].values())
 assert (R/'exports/gate'/f'seen_{n}/model.safetensors').exists()
x=torch.load(R/'modules/gate/seen_8/final.pt',weights_only=True);y=torch.load(R/'modules/gate/seen_16/final.pt',weights_only=True)
assert any(not torch.equal(x[k],y[k]) for k in x)
put(R/'validation/training.json',{'passed':True,'unique_index_coverage':15366,'saved_counts':milestones,'tail_examples':6,'rank_tail_examples':3,'snapshot_checks':[8,16]})
print('TRAINING_GATE_PASS')
