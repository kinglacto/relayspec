from pathlib import Path
import sys,time,gc,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from probes import geometry,export_probe
from runtime import setup,dflash_generate
import torch
pair=sys.argv[1];c=read(R/'validation_audit'/f'{pair}.json');t=time.time();geometry(c,True)
modes=['delta1','delta2','delta32','delta128','radial','perpendicular','hook_control','fusion_remove','random_remove']+[f'restore{i}' for i in range(5)]
report={'pair':pair,'preflight':True,'geometry_seconds':time.time()-t,'modes':[]}
for mode in modes:
 entry={'mode':mode}
 try:
  export_probe(c,mode,True);e=R/'validation_probes'/pair/mode
  target,wrapped,draft,tok,stops=setup(c,export=e)
  row=min(read(path(c['eval']['math'])),key=lambda x:len(x['prompt_token_ids']));ids=torch.tensor([row['prompt_token_ids']],device='cuda')
  ref=dflash_generate(draft,target,ids,64,stops,0,1,0,block_size=1,return_stats=True);out=dflash_generate(draft,wrapped,ids,64,stops,0,1,0,block_size=16,return_stats=True)
  a=ref.output_ids[0,ids.shape[1]:].tolist();b=out.output_ids[0,ids.shape[1]:].tolist();entry.update(passed=a==b,output=b,reference=a,acceptance_lengths=out.acceptance_lengths)
  del target,wrapped,draft;gc.collect();torch.cuda.empty_cache()
 except Exception as e:entry.update(passed=False,error=repr(e),traceback=traceback.format_exc())
 report['modes'].append(entry);put(R/'validation_audit'/f'{pair}_probe_matrix.json',report);print(mode,entry['passed'],entry.get('error',''),flush=True)
report['complete']=True;report['passed']=all(x['passed'] for x in report['modes']);put(R/'validation_audit'/f'{pair}_probe_matrix.json',report)
