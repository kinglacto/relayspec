from launch import *
EV=EXTRA+'\nexport PYTHONPATH='+str(Path(c.REMOTE)/'setup/runtime')+':'+P+'/setup/safe_draft_runtime:'+c.REMOTE+':'+P
nodes=[]
def node(stage,cmd,domain,gpus=1,minutes=30,deps=(),evaluate=False):
 c.shell(stage,cmd,(EV if evaluate else EXTRA)+'\nexport SD_DOMAIN='+domain)
 nodes.append(dict(stage=stage,gpus=gpus,minutes=minutes,deps=list(deps)))
def evaluation(domain,variant,dep,model_tag=None,label=None):
 label=label or variant;model_tag=model_tag or domain+'_s42';stage=f'probe_{domain}_{label}'
 node(stage,f'python evaluate.py --variant {variant} --model-tag {model_tag} --tag probe_{label} --count 8',domain,minutes=30,deps=[dep] if dep else [],evaluate=True)
 # Each probe's validator uses its exact source indices; selected in evaluate.py.
 nodes[-1]['probe']={'domain':domain,'variant':variant,'tag':'probe_'+label,'count':8}
 for i in range(4):
  node(f'eval_{domain}_{label}_{i}',f'python evaluate.py --variant {variant} --model-tag {model_tag} --tag full_{label} --count 128 --worker {i} --workers 4',domain,minutes=15 if domain=='math' else 100,deps=[stage],evaluate=True)
  nodes[-1]['full']={'domain':domain,'variant':variant,'label':label,'tag':'full_'+label,'worker':i}

for domain in ['math','kicad']:
 kinds=['maps_r2','maps_r30','fusion_r50','maps_r56','maps_r112','maps_r30_random','maps_full']+(['bias'] if domain=='math' else [])
 for kind in kinds:
  stage=f'fit_{domain}_{kind}_s42'
  node(stage,f'torchrun --standalone --nproc_per_node=2 train.py --kind {kind} --tag full --output-tag {domain}_s42 --epochs 3',domain,2,12 if domain=='math' else 25)
  evaluation(domain,kind,stage)
  if kind in ['maps_r56','maps_full']:
   comp='compress_'+domain+'_'+kind
   node(comp,f'python compress.py --tag {domain}_s42 --source {kind}',domain,minutes=8,deps=[stage])
   variants=[kind+'_svd'+str(k) for k in [1,2,4]]+[kind+'_tail2']+(['maps_full_svd56'] if kind=='maps_full' else [])
   for v in variants:evaluation(domain,v,comp)
# Existing explicitly submitted control training is reused verbatim, not submitted twice.
nodes.append({'stage':'train_kicad_controls','gpus':2,'minutes':55,'deps':[]})
for kind in ['draft_r3','fusion_r2','bias']:evaluation('kicad',kind,'train_kicad_controls')
nodes.append({'stage':'kicad_tail','gpus':1,'minutes':10,'deps':[]});evaluation('kicad','fusion_tail2','kicad_tail')
(R/'setup/graph.json').write_text(json.dumps(nodes,indent=2)+'\n')
print('Graph',len(nodes),'nodes; full variants',sum('probe' in x for x in nodes))
