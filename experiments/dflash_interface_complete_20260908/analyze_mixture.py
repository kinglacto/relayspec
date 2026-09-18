"""Training-only router diagnostics; outside timed inference and fitting loop."""
from common import *
import torch,time
@torch.no_grad()
def analyze(layer,dst):
 started=time.perf_counter();saved=layer.domain;result={}
 for domain,name in enumerate(['math','kicad']):
  source=R.parent/('dflash_lora_objective_20260907' if domain==0 else 'dflash_kicad_mapping_20260908');hs=[];ids=[]
  for path in sorted((source/'features/full').glob('*.pt'))[:4]:
   s=torch.load(path,weights_only=True,mmap=True)
   for i,row in enumerate(s['rows']):
    start=len(row['prompt_token_ids']);end=len(row['full_ids']);positions=sorted({start,(start+end-1)//2,end-1});assert positions[0]>=start
    hs.append(s['features'][i][positions].cuda());ids.append(row.get('group_id',row.get('id',str(i))))
  x=torch.cat(hs);E,G,r,I=layer.A.shape;x=x.reshape(-1,G,I).transpose(0,1)
  for selected in [domain,1-domain]:
   layer.select(selected);p=layer.weights(x);entropy=-(p*p.clamp_min(1e-20).log()).sum(-1)
   result[name+('/correct_id' if selected==domain else '/flipped_id')]={'points':x.shape[1],'mean_expert_probabilities_by_group':p.mean(1).cpu().tolist(),'mean_entropy_by_group':entropy.mean(1).cpu().tolist(),'argmax_own_expert_fraction_by_group':(p.argmax(-1)==domain).float().mean(1).cpu().tolist()}
  result[name+'/source']={'training_group_ids':ids,'positions':'first/midpoint/last response positions from first four source shards'}
 layer.select(saved)
 put(dst/'router_diagnostics.json',{'training_only':True,'not_evaluation_accuracy':True,'seconds':time.perf_counter()-started,'results':result})
