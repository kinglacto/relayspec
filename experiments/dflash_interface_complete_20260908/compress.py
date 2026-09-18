from model import *
from truncate import factors

def main(a):
 torch.backends.cuda.matmul.allow_tf32=False
 parent=R/'modules'/a.tag/a.source
 saved=torch.load(parent/'final.pt',weights_only=True,map_location='cuda')
 base=load_file(PAIR/'draft/model.safetensors');w0=base['fc.weight'].float().cuda();out={};energy=[]
 for rank in [1,2,4]:
  ws=[];params={}
  for i in range(5):
   w=saved[f'fc.A.{i}'] if a.source=='maps_full' else saved[f'fc.B.{i}']@saved[f'fc.A.{i}']
   b,aa=factors(w,rank);ws.append(b@aa);params[f'B{i}']=b.cpu();params[f'A{i}']=aa.cpu()
  name=a.source+'_svd'+str(rank);out[name]=(ws,params)
 ws=[]
 for i in range(5):
  w=saved[f'fc.A.{i}'] if a.source=='maps_full' else saved[f'fc.B.{i}']@saved[f'fc.A.{i}'];b,aa=factors(w,2);ws.append(w-b@aa)
 out[a.source+'_tail2']=(ws,{})
 if a.source=='maps_full':
  ws=[];params={}
  for i in range(5):
   b,aa=factors(saved[f'fc.A.{i}'],56);ws.append(b@aa);params[f'B{i}']=b.cpu();params[f'A{i}']=aa.cpu()
  out['maps_full_svd56']=(ws,params)
 for name,(ws,params) in out.items():
  dst=R/'exports'/a.tag/name;dst.mkdir(parents=True,exist_ok=True);base['fc.weight']=torch.cat([w0[:,i*2560:(i+1)*2560]@ws[i] for i in range(5)],1).cpu().bfloat16().contiguous();save_file(base,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text());m=R/'modules'/a.tag/name;m.mkdir(parents=True,exist_ok=True)
  if params:save_file(params,str(m/'factors.safetensors'))
  put(m/'summary.json',{'source':a.source,'factor_parameters':sum(x.numel() for x in params.values()),'method':'independent raw FP32 map SVD; no residual or identity addition; inherits source training cost','map_energy_ratios':[float(ws[i].square().sum()/(saved[f'fc.A.{i}'] if a.source=='maps_full' else saved[f'fc.B.{i}']@saved[f'fc.A.{i}']).square().sum()) for i in range(5)]})
 print('COMPRESSED',a.tag,a.source,list(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--source',choices=['maps_r56','maps_full'],required=True);main(p.parse_args())
