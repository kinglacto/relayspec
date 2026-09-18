"""Section5: epsilon/gain-aware RMSNorm finite-change versus Jacobian on heldout features.
Analytic diagnostic, not a new decoder or speedup estimate. Live mean/radial/tangent timings come from evaluate.py.
"""
from common import *
import torch,argparse,time
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('--validate-only',action='store_true');a=p.parse_args()
def norm(u,g,eps):return u*torch.rsqrt(u.square().mean(-1,keepdim=True)+eps)*g
def jac(u,b,g,eps):
 r2=u.square().mean(-1,keepdim=True)+eps
 return (b-u*(u*b).mean(-1,keepdim=True)/r2)*torch.rsqrt(r2)*g
# Deterministic CPU FP64 derivative audit, including zero input and radial/tangent cases.
torch.manual_seed(42);u=torch.randn(5,32,dtype=torch.float64);g=torch.rand(32,dtype=torch.float64)+.2;b=torch.randn(32,dtype=torch.float64);eps=1e-6
errors=[]
for uu,bb,step in [(u,b,1e-5),(u,u,1e-5),(u,b-(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True)*u,1e-5),(torch.zeros_like(u),b,1e-9)]:
 exact=jac(uu,bb,g,eps);fd=(norm(uu+step*bb,g,eps)-norm(uu-step*bb,g,eps))/(2*step)
 err=float((fd-exact).norm()/exact.norm().clamp_min(1e-20));assert err<.001,err;errors.append(err)
put(R/'validation/rms_derivative.json',{'passed':True,'relative_errors':errors,'dtype':'float64','tests':['generic','radial','tangent','zero'],'source_sha256':sha(R/'rms_geometry.py')})
if a.validate_only:print('RMS_DERIVATIVE_PASSED',errors);raise SystemExit
assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False
state=load_file(PAIR/'draft/model.safetensors');F=state['fc.weight'].cuda().float();g=state['hidden_norm.weight'].cuda().double();eps=json.loads((PAIR/'draft/config.json').read_text())['rms_norm_eps'];start=time.perf_counter()
for d in ['math','kicad','nanocoder']:
 b=torch.load(R/'exports'/d/'mean/context_bias.pt',weights_only=True).cuda().double();items=[]
 if d=='nanocoder':
  for p in sorted((R.parent/'dflash_nanocoder_scale_20260909/features/probe_all').glob('*.pt')):
   z=torch.load(p,weights_only=True,mmap=True);items.extend(zip(z['rows'],z['features']))
  assert len(items)==128;items.sort(key=lambda x:(len(x[0]['full_ids']),x[0]['group_id']));items=[items[round(i*127/31)] for i in range(32)]
 else:
  for p in sorted((R.parent/'dflash_coding_diagnosis_20260909/features'/('adapted_'+d)).glob('*.pt')):
   z=torch.load(p,weights_only=True,mmap=True);items.append((z['row'],z['h']))
 assert len(items)==32
 train={x['group_id'] for x in json.loads((R/'setup'/f'{d}_train.json').read_text())};ev={x['group_id'] for x in json.loads((R/'setup'/f'{d}_eval.json').read_text())};records=[]
 for row,h in items:
  assert row['group_id'] in ev and row['group_id'] not in train
  u=(h.cuda().float()@F.T).double();n=len(row['prompt_token_ids'])
  for label,x in [('prompt',u[:n]),('response',u[n:])]:
   if not len(x):continue
   radial=(x*b).sum(-1,keepdim=True)/x.square().sum(-1,keepdim=True).clamp_min(1e-20)*x
   actual=norm(x+b,g,eps)-norm(x,g,eps);linear=jac(x,b,g,eps);delta=linear-actual
   scale=1+(x*b).sum(-1)/x.square().sum(-1).clamp_min(1e-20)
   records.append({'group_id':row['group_id'],'segment':label,'positions':len(x),'relative_jacobian_error':float(delta.norm()/actual.norm().clamp_min(1e-20)),'error_squared':float(delta.square().sum()),'actual_shift_squared':float(actual.square().sum()),'radial_energy':float(radial.square().sum()),'bias_energy':float(b.square().sum())*len(x),'sign_crossings':int((scale<=0).sum()),'minimum_radial_scale':float(scale.min())})
 summary={}
 for segment in ['prompt','response']:
  rr=[x for x in records if x['segment']==segment];values=torch.tensor([x['relative_jacobian_error'] for x in rr],dtype=torch.float64)
  summary[segment]={'prefix_median_relative_error':float(values.quantile(.5)),'prefix_q25_q75':values.quantile(torch.tensor([.25,.75],dtype=torch.float64)).tolist(),'global_relative_error':(sum(x['error_squared'] for x in rr)/sum(x['actual_shift_squared'] for x in rr))**.5,'radial_energy_fraction':sum(x['radial_energy'] for x in rr)/sum(x['bias_energy'] for x in rr),'positions':sum(x['positions'] for x in rr),'sign_crossings':sum(x['sign_crossings'] for x in rr)}
 put(R/'results'/f'rms_geometry_{d}.json',{'complete':True,'summary':summary,'rows':records,'epsilon':eps,'mean_sha256':sha(R/'exports'/d/'mean/context_bias.pt'),'new_training_seconds':0,'scope':'fixed-prefix RMSNorm geometry; live mean/radial/tangent speedups measured separately'})
 print('RMS_DONE',d,summary['response'],flush=True)
put(R/'results/rms_geometry_complete.json',{'complete':True,'seconds':time.perf_counter()-start})
