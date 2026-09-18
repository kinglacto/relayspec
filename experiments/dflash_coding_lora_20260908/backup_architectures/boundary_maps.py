from maps_model import *
def main(kind):
 examples=[]
 for p in (PREV/'features/check_native').glob('*.pt'):
  d=torch.load(p,weights_only=True,mmap=True)
  examples.extend(zip(d['rows'],d['features']))
 chosen=[min(examples,key=lambda x:len(x[0]['output_ids'])),max(examples,key=lambda x:len(x[0]['full_ids']))]
 chosen.extend((x,h) for x,h in examples if x['finish_reason']=='length' and x['group_id']!=chosen[1][0]['group_id'])
 result={}
 for kind in [kind]:
  model,_=build(kind);model.train();seen=[]
  for x,h in chosen:
   ids=torch.tensor([x['full_ids']],device='cuda');states=h[None].cuda();mask=torch.zeros_like(ids,dtype=torch.float32);mask[:,len(x['prompt_token_ids']):]=1
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=model(ids,states,mask,collect_detailed_metrics=False)
   loss.backward();assert torch.isfinite(loss)
   assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
   model.zero_grad(set_to_none=True)
   seen.append({'group_id':x['group_id'],'length':len(x['full_ids']),'completion_length':len(x['output_ids']),'finish_reason':x['finish_reason'],'loss':float(loss)})
  result[kind]=seen;del model;torch.cuda.empty_cache()
 put(R/('validation/boundary_'+kind+'.json'),{'passed':True,'examples':result});print('BOUNDARY_PASS',json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=VARIANTS,required=True);main(p.parse_args().kind)
