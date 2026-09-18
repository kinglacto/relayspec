"""Build bounded shared-serving gates, then full jobs after manual audit."""
from launch import *
import argparse
nodes=[]
def node(stage,cmd,gpus=1,minutes=15,deps=(),extra=EXTRA,**meta):
 c.shell(stage,cmd,extra);nodes.append(dict(stage=stage,gpus=gpus,minutes=minutes,deps=list(deps),**meta))
def serving(bank,mode,tag,count,worker=0,workers=1,deps=()):
 stage=f'shared_{bank}_{mode}_{tag}_{worker}'
 env=EXTRA+'\nexport PYTHONPATH='+c.REMOTE+'/setup/shared_runtime:'+P+'/setup/safe_draft_runtime:'+c.REMOTE+':'+P
 env+='\nexport SD_SERVE_MODE='+mode+'\nexport SD_EXPERT_BANK='+c.REMOTE+'/setup/'+bank+'_bank.pt'
 env+='\nexport SD_MIXTURE_CHECKPOINT='+c.REMOTE+'/exports/'+bank+'_mixture/'+mode+'/mixture.pt'
 node(stage,f'python serve.py --bank {bank} --mode {mode} --tag {tag} --count {count} --worker {worker} --workers {workers}',minutes=40 if tag=='probe' else 150 if mode=='ar' else 110,deps=deps,extra=env,shared=dict(bank=bank,mode=mode,tag=tag,count=count,worker=worker,workers=workers))
 return stage

def main(a):
 selection=json.loads((R/'results/selection.json').read_text());assert not selection.get('moe_on_hold'),'User holds MoE pending coding LoRA study';banks=selection['deployment_architectures']
 if a.phase=='check':
  for bank in banks:
   prep='bank_'+bank;node(prep,f'python prepare_bank.py --kind {bank}',minutes=5)
   for kind in ['router','joint']:
    node(f'mixture_check_{bank}_{kind}',f'python check_mixture.py --bank {bank} --kind {kind}',minutes=8,deps=[prep])
    node(f'mixture_ddp_check_{bank}_{kind}',f'torchrun --standalone --nproc_per_node=2 joint_train.py --bank {bank} --kind {kind} --tag full --output-tag {bank}_ddp_check --max-steps 4',gpus=2,minutes=8,deps=[f'mixture_check_{bank}_{kind}'])
   # Initial runtime gates for unchanged native, AR and resident expert selection.
   for mode in (['ar','native','select'] if bank==banks[0] else ['select']):serving(bank,mode,'probe',3,deps=[prep])
 else:
  assert json.loads((R/'validation/manual_gate_deployment.json').read_text())['passed']
  for bank in banks:
   for kind in ['router','joint']:
    fit=f'mixture_fit_{bank}_{kind}';node(fit,f'torchrun --standalone --nproc_per_node=2 joint_train.py --bank {bank} --kind {kind} --tag full --output-tag {bank}_mixture --epochs 3',gpus=2,minutes=45)
    probe=serving(bank,kind,'probe',3,deps=[fit])
    for i in range(4):serving(bank,kind,'full',128,i,4,[probe])
   for mode in (['ar','native','select'] if bank==banks[0] else ['select']):
    for i in range(4):serving(bank,mode,'full',128,i,4)
 (R/'setup'/f'deployment_{a.phase}_graph.json').write_text(json.dumps(nodes,indent=2)+'\n')
 print(a.phase,len(nodes))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['check','full'],required=True);main(p.parse_args())
