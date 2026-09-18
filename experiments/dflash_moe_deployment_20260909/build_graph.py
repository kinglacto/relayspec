from launch import *
import argparse
nodes=[]
def node(stage,cmd,gpus=1,minutes=15,deps=(),extra=EXTRA,**meta):
 c.shell(stage,cmd,extra);nodes.append(dict(stage=stage,gpus=gpus,minutes=minutes,deps=list(deps),**meta));return stage

def serving(bank,mode,tag,count,worker=0,workers=1,deps=(),checkpoint_tag=None):
 stage=f'shared_{bank}_{mode}_{tag}_{worker}'
 env=EXTRA+'\nexport PYTHONPATH='+c.REMOTE+'/setup/shared_runtime:'+P+'/setup/safe_draft_runtime:'+c.REMOTE+':'+P
 env+='\nexport SD_SERVE_MODE='+mode+'\nexport SD_EXPERT_BANK='+c.REMOTE+'/setup/'+bank+'_bank.pt'
 env+='\nexport SD_MIXTURE_CHECKPOINT='+c.REMOTE+'/exports/'+(checkpoint_tag or bank)+'/'+mode+'/mixture.pt'
 return node(stage,f'python serve.py --bank {bank} --mode {mode} --tag {tag} --count {count} --worker {worker} --workers {workers}',minutes=40 if tag in ['probe','checkmix'] else 90,deps=deps,extra=env,measurement=f'measurements/shared_{bank}_{mode}_{tag}/part{worker}.json')

def main(phase):
 for bank in ['pair','triple']:
  if phase=='check':
   for kind in ['router','scratch']:
    ck=node(f'check_{bank}_{kind}',f'python check.py --bank {bank} --kind {kind}',minutes=10,validation=f'validation/check_{bank}_{kind}.json')
    ddp=node(f'ddp_{bank}_{kind}',f'torchrun --standalone --nproc_per_node=2 train.py --bank {bank} --kind {kind} --output-tag check_{bank} --max-steps {8 if bank=="pair" else 12}',gpus=2,minutes=12,deps=[ck],summary=f'modules/check_{bank}/{kind}/summary.json')
    serving(bank,kind,'checkmix',3,deps=[ddp],checkpoint_tag='check_'+bank)
   for mode in ['ar','native','select']:serving(bank,mode,'probe',3)
  else:
   for kind in ['router','scratch']:
    fit=node(f'fit_{bank}_{kind}',f'torchrun --standalone --nproc_per_node=2 train.py --bank {bank} --kind {kind} --output-tag {bank}',gpus=2,minutes=60,summary=f'modules/{bank}/{kind}/summary.json')
    probe=serving(bank,kind,'probe',3,deps=[fit])
    for i in range(4):serving(bank,kind,'full',128,i,4,[probe])
   for mode in ['native','select']:
    for i in range(4):serving(bank,mode,'full',128,i,4)
 if phase=='full':
  pairfull=[x['stage'] for x in nodes if x['stage'].startswith('shared_pair_') and '_full_' in x['stage']]
  fits=['fit_triple_router','fit_triple_scratch']
  for x in nodes:
   if x['stage'] in fits:x['deps']=pairfull
   if x['stage'].startswith('shared_triple_') and x['stage'].endswith('probe_0'):x['deps']=list(dict.fromkeys(x['deps']+fits))
   if x['stage'].startswith(('shared_triple_native_full','shared_triple_select_full')):x['deps']=fits
 c.put(R/'setup'/f'{phase}_graph.json',nodes);print(phase,len(nodes))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['check','full']);main(p.parse_args().phase)
