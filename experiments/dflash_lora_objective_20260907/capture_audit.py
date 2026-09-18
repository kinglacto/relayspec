"""Check native-runtime capture against prior samples and audit saved rollout boundaries."""
from common import *
import torch
def main():
 dense=torch.load(R/'features/check_native/00000.pt',weights_only=True)
 prior=torch.load(OLD/'features/full/adapted/00000.pt',weights_only=True)
 errors=[]
 for h,p,x,y in zip(dense['features'],prior['positions'],dense['rows'],prior['features']):
  assert len(h)==len(x['full_ids']);assert x['full_ids']==x['prompt_token_ids']+x['output_ids']
  z=h[p];errors.append(float((z.float()-y.float()).square().sum()/y.float().square().sum()))
 assert max(errors)<1e-3,errors
 rows=[x for p in sorted((OLD/'rollouts/full').glob('*.json')) for x in json.loads(p.read_text())['rows']]
 assert len(rows)==4096 and len({x['group_id'] for x in rows})==4096
 assert all(len(x['output_ids'])>=2 and len(x['full_ids'])<=5120 and x['full_ids']==x['prompt_token_ids']+x['output_ids'] for x in rows)
 put(R/'validation/capture_audit.json',{'passed':True,'comparison':'fresh dense native-runtime capture vs old25% capture, differences include kernel/batching numerics','relative_mse':errors,'min_completion':min(len(x['output_ids']) for x in rows),'max_completion':max(len(x['output_ids']) for x in rows),'max_sequence':max(len(x['full_ids']) for x in rows),'finish_reasons':{k:sum(x['finish_reason']==k for x in rows) for k in {x['finish_reason'] for x in rows}},'source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
 print('CAPTURE_AUDIT_PASS',max(errors),flush=True)
if __name__=='__main__':main()
