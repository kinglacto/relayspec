"""Small real-model export/inference audit, not a benchmark or full evaluation."""
from pathlib import Path
import sys,json,time,gc,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from runtime import setup,dflash_generate
import torch
pair=sys.argv[1];c=read(R/'validation_audit'/f'{pair}.json');fits=[x for x in read(R/'setup/manifest.json')['fits'] if x['pair']==pair and x['recipe']['examples']==4096]
if pair=='T3':fits=[x for x in fits if x['kind']!='body128']
cases=[{'id':pair+'_ar','method':'ar'},{'id':pair+'_initial','method':'initial'}]
if c['native_draft']:cases+=[{'id':pair+'_native','method':'native'}]
cases += [{'id':f['id'],'method':'mapped','fit':True} for f in fits]
report={'pair':pair,'preflight_only':True,'cases':[],'config_sha256':revision(c),'code_sha256':code_hashes()}
for case in cases:
 dest=R/'validation_audit'/f'{pair}_inference_matrix.json'
 entry={'case':case['id'],'checks':[]};t0=time.time()
 try:
  export=R/'validation_fits'/case['id']/'export' if case.get('fit') else None
  if export:
   deadline=time.time()+900
   while not (export/'export.json').exists():
    if time.time()>deadline:raise TimeoutError('No preflight export')
    time.sleep(3)
  target,wrapped,draft,tok,stops=setup(c,case['method'],export)
  tasks=['math','gsm','code','chat'] if not case.get('fit') or 'fivew_auf_n4096_a32' in case['id'] else ['math','code']
  for task in tasks:
   rows=sorted(read(path(c['eval'][task])),key=lambda x:len(x['prompt_token_ids']))
   selected=[rows[0],rows[-1]] if len(tasks)==4 else [rows[len(rows)//2]]
   for row in selected:
    ids=torch.tensor([row['prompt_token_ids']],device='cuda');cap=64
    ar=dflash_generate(draft,target,ids,cap,stops,0,1,0,block_size=1,return_stats=True)
    got=dflash_generate(draft,wrapped,ids,cap,stops,0,1,0,block_size=1 if case['method']=='ar' else 16,return_stats=True)
    a=ar.output_ids[0,ids.shape[1]:].tolist();b=got.output_ids[0,ids.shape[1]:].tolist()
    entry['checks'].append({'id':row['id'],'task':task,'prompt_length':ids.shape[1],'agreement':a==b,'reference':a,'output':b,'text':tok.decode(b,skip_special_tokens=True),'acceptance_lengths':got.acceptance_lengths,'first_mismatch':next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if a!=b else None)})
  entry['passed']=all(x['agreement'] for x in entry['checks'])
  del target,wrapped,draft,tok;gc.collect();torch.cuda.empty_cache()
 except Exception as e:entry.update(passed=False,error=repr(e),traceback=traceback.format_exc())
 entry['wall_seconds']=time.time()-t0;report['cases'].append(entry);put(dest,report)
 print(case['id'],entry['passed'],entry.get('error',''),flush=True)
report['complete']=True;report['passed']=all(x['passed'] for x in report['cases']);put(dest,report)
