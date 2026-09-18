from launch import *
nodes=[]
def node(stage,cmd,gpus=1,minutes=30,deps=(),**meta):
 c.shell(stage,cmd,EXTRA);nodes.append(dict(stage=stage,gpus=gpus,minutes=minutes,deps=list(deps),**meta));return stage
boot=node('bootstrap','python bootstrap.py',minutes=3)
gen=[node(f'generate_full_{i}',f'python generate.py --tag full --count 4096 --cap 4096 --worker {i} --workers 4',minutes=70,deps=[boot]) for i in range(4)]
cap=[node(f'capture_full_{i}',f'python capture.py --tag full --worker {i} --workers 4',minutes=45,deps=gen) for i in range(4)]
fit=node('fit_fusion_r56','python validate_collection.py --tag full --count 4096\ntorchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --epochs 3',gpus=2,minutes=30,deps=cap)
comp=node('compress_fusion_r2_ready','python compress.py',minutes=6,deps=[fit])
ars=[node(f'eval_full_ar_{i}',f'python evaluate.py --variant ar --tag full --count 128 --worker {i} --workers 4',minutes=60,deps=cap,eval=dict(variant='ar',tag='full',worker=i,workers=4,count=128)) for i in range(4)]
for v in ['native','fusion_r56','fusion_svd2']:
 deps=[]
 if v!='native':
  deps=[node('probe_'+v,f'python evaluate.py --variant {v} --tag probe --count 18',minutes=20,deps=[fit if v=='fusion_r56' else comp],eval=dict(variant=v,tag='probe',worker=0,workers=1,count=18))]
 for i in range(4):node(f'eval_full_{v}_{i}',f'python evaluate.py --variant {v} --tag full --count 128 --worker {i} --workers 4',minutes=35,deps=deps+ars,eval=dict(variant=v,tag='full',worker=i,workers=4,count=128))
(R/'setup/graph.json').write_text(json.dumps(nodes,indent=2)+'\n');print('Prepared',len(nodes),'stages; launch requires manual training/target gate.')
