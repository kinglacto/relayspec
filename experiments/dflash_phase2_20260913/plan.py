"""Generate the bounded P1–P5 manifest and scripts; never submit jobs."""
import argparse,shlex
from common import *
def cell(pair,kind,loss,n=4096,a=32):return f'{pair}_{kind}_{loss}_n{n}_a{a}'
def build(include_t4=False):
 fits={};jobs=[]
 def fit(pair,kind,loss,section,n=4096,a=32,tasks=('math','gsm','code','chat')):
  key=cell(pair,kind,loss,n,a)
  if key in fits:return key
  row={'id':key,'pair':pair,'kind':kind,'loss':loss,'section':section,'recipe':{**RECIPE,'examples':n,'anchors':a},'eval_tasks':list(tasks)};fits[key]=row
  return key
 pairs=['T1','T2','T3']+(['T4'] if include_t4 else [])
 for pair in pairs:
  for loss in ['mse','auf','decay7']:fit(pair,'fivew',loss,'P1')
  for loss in ['auf','decay7']:fit(pair,'body128',loss,'P1')
 for pair in ['T1','T3']:
  for kind in ['fusion','ba28','ba56','ba128','joint']:
   for loss in ['auf','decay7']:fit(pair,kind,loss,'P2',tasks=('math','code'))
 for n,a in [(4096,a) for a in [8,24,32,64,128]]+[(n,32) for n in [8192,12288,16384]]:
  fit('T1','fivew','auf','P3',n,a,('math','code'))
 for pair in pairs:
  jobs.append({'id':pair+'_capture','stage':'capture','pair':pair,'examples':4096,'gpus':1,'dependencies':[],'release':'capture'})
 jobs.append({'id':'T1_capture_scaling','stage':'capture','pair':'T1','examples':16384,'gpus':1,'dependencies':['T1_capture'],'release':'capture','section':'P3'})
 for f in fits.values():
  jobs.append({'id':f['id'],'stage':'train','pair':f['pair'],'gpus':2,'dependencies':['T1_capture_scaling' if f['recipe']['examples']>4096 else f['pair']+'_capture'],'release':'train'})
  for task in f['eval_tasks']:jobs.append({'id':f['id']+'_'+task,'stage':'eval','pair':f['pair'],'cell':f['id'],'task':task,'gpus':1,'dependencies':[f['id']],'release':'eval'})
 for pair in pairs:
  for method in ['ar','native','initial']:
   for task in ['math','gsm','code','chat']:
    jobs.append({'id':f'{pair}_{method}_{task}','stage':'eval','pair':pair,'method':method,'task':task,'gpus':1,'dependencies':[],'release':'eval'})
 probes=['delta1','delta2','delta32','delta128','radial','perpendicular','fusion_remove','random_remove']+[f'restore{i}' for i in range(5)]
 for pair,modes in [('T1',probes),('T3',['delta128','radial','perpendicular'])]:
  key=cell(pair,'fivew','auf')
  jobs.append({'id':pair+'_geometry','stage':'geometry','pair':pair,'gpus':1,'dependencies':[cell(pair,'fivew',l) for l in ['mse','auf','decay7']],'release':'probe'})
  for mode in ['hook_control']+modes:
   keyp=f'{pair}_probe_{mode}'
   jobs.append({'id':keyp,'stage':'probe','pair':pair,'cell':key,'probe':mode,'gpus':1,'dependencies':[key,pair+'_geometry'],'release':'probe'})
   jobs.append({'id':keyp+'_math','stage':'eval','pair':pair,'cell':key,'probe':mode,'task':'math','gpus':1,'dependencies':[keyp],'release':'probe'})
 jobs.append({'id':'T1_serve_export','stage':'serve_export','pair':'T1','gpus':0,'dependencies':[cell('T1','fivew','auf')],'release':'serve','scope_authorization_required':True})
 for clients in [1,4,8,16,32]:
  for method in ['ar','native','mapped']:
   jobs.append({'id':f'T1_serve_{method}_c{clients}','stage':'serve','pair':'T1','method':method,'clients':clients,'gpus':1,'dependencies':['T1_serve_export'] if method=='mapped' else [],'release':'serve','scope_authorization_required':True})
 return {'version':1,'max_concurrent_gpus':8,'status':'prepared_not_submitted','fits':list(fits.values()),'jobs':jobs,'conditional_T4':include_t4,'optional_extra_probe_slots':2}
def main():
 p=argparse.ArgumentParser();p.add_argument('--include-t4',action='store_true');a=p.parse_args();m=build(a.include_t4)
 put(R/'setup/manifest.json',m)
 scripts=R/'scripts';scripts.mkdir(exist_ok=True)
 for job in m['jobs']:
  # CPU-side wrapper delegates GPU allocation to sbatch; it cannot submit anything itself.
  cmd=' '.join(shlex.quote(x) for x in ['python3',str(R.relative_to(ROOT)/'run.py'),'--job',job['id']])
  (scripts/(job['id']+'.sh')).write_text('#!/bin/bash\nset -euo pipefail\ncd "${SPEC_DECODE_ROOT:?set project root}"\n'+cmd+'\n')
 print(json.dumps({'fits':len(m['fits']),'jobs':len(m['jobs']),'P2_pairs':['T1','T3'],'status':m['status']}))
if __name__=='__main__':main()
