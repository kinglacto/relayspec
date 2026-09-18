"""Causal correction decomposition on fixed actual adapted-target prefixes."""
from probe_model import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--gate',action='store_true');a=p.parse_args()
S=R.parent/'dflash_steering_20260909';model,F0=build();domain=DOMAIN

def state(kind,dom=DOMAIN):return torch.load(S/'modules'/dom/kind/'final.pt',weights_only=True,map_location='cuda')
def factors_of(s):return next(v.float() for k,v in s.items() if 'lora_A' in k),next(v.float() for k,v in s.items() if 'lora_B' in k)
A,B=factors_of(state('fusion_r56'));Ac,Bc=factors_of(state('bias_fusion'))
b=state('bias')['fc.bias'].float();bc=state('bias_fusion')['fc.bias'].float()
other='kicad' if DOMAIN=='math' else 'math';bo=state('bias',other)['fc.bias'].float();bo=bo*(b.norm()/bo.norm())
reader=torch.load(S/'results'/f'reader_{DOMAIN}.pt',weights_only=True,map_location='cuda');reader_info=json.loads((S/'results'/f'reader_{DOMAIN}.json').read_text());assert reader_info['passed']
random_reader=torch.load(R/'setup'/f'random_reader_{DOMAIN}.pt',weights_only=True,map_location='cuda');random_info=json.loads((R/'setup'/f'random_reader_{DOMAIN}.json').read_text());assert random_info['passed']
mu=torch.tensor(json.loads((S/'results'/f'mean_{DOMAIN}.json').read_text())['mean'],device='cuda')
eps=model.draft_model.config.rms_norm_eps;g=model.draft_model.hidden_norm.weight.float()
def norm(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*g
def cos(x,y):return float((x*y).sum()/(x.norm()*y.norm()).clamp_min(1e-20))
geometry={'bias_norm':float(b.norm()),'mean_norm':float(mu.norm()),'bias_mean_cosine':cos(b,mu),'combo_bias_cosine':cos(b,bc)}
for name,aa,bb in [('fusion',A,B),('combo',Ac,Bc)]:
 _,ra=torch.linalg.qr(aa.T,mode='reduced');_,rb=torch.linalg.qr(bb,mode='reduced');v=torch.linalg.svdvals(rb@ra.T).square();geometry[name+'_top2_weight_energy']=float(v[:2].sum()/v.sum())
paths=sorted((R.parent/'dflash_coding_diagnosis_20260909/features'/('adapted_'+DOMAIN)).glob('*.pt'));assert len(paths)==32
if a.gate:paths=[paths[0],paths[-1]]
out=[];t=time.perf_counter()
for path in paths:
 x=torch.load(path,weights_only=True,mmap=True);row=x['row'];h=x['h'].cuda().float();u=h@F0.T;c=(h@A.T)@B.T;cc=(h@Ac.T)@Bc.T
 assert row['group_id'] not in reader_info['training_group_ids'] and row['group_id'] not in random_info['training_group_ids']
 random_scalar=h@random_reader['reader_input'];scalar=h@reader['reader_input'];svscalar=h@reader['svd_input'];constant_reader=scalar[:,None]*reader['reader_output'];svd1=svscalar[:,None]*reader['svd_output']
 radial=(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u;tangent=b-radial
 assert torch.allclose(radial+tangent,b.expand_as(u),atol=1e-5,rtol=1e-5)
 radial_scale=1+(u*b).sum(-1)/u.square().sum(-1).clamp_min(1e-20)
 r2=u.square().mean(-1,keepdim=True)+eps;jac=(b-u*(u*b).mean(-1,keepdim=True)/r2)*torch.rsqrt(r2)*g
 actual=norm(u+b)-norm(u);sl=slice(len(row['prompt_token_ids']),None)
 geo={'rms_linearization_relative_error':float((jac[sl]-actual[sl]).norm()/actual[sl].norm()),'radial_bias_energy_fraction':float(radial[sl].square().sum()/(b.square().sum()*len(u[sl]))),'normalized_shift_norm':float(actual[sl].norm()),'radial_min_scale':float(radial_scale[sl].min()),'radial_sign_crossing_fraction':float((radial_scale[sl]<=0).float().mean()),'relative_bias_norm_mean':float((b.norm()/u[sl].norm(dim=-1)).mean()),'response_positions':len(u[sl]),'random_scalar_sum':float(random_scalar[sl].double().sum()),'random_scalar_square_sum':float(random_scalar[sl].double().square().sum()),'reader_scalar_sum':float(scalar[sl].double().sum()),'reader_scalar_square_sum':float(scalar[sl].double().square().sum()),'svd_scalar_sum':float(svscalar[sl].double().sum()),'svd_scalar_square_sum':float(svscalar[sl].double().square().sum()),'fusion_correction_sum':c[sl].double().sum(0).cpu().tolist(),'fusion_correction_energy':float(c[sl].square().sum()),'combined_correction_sum':(cc[sl]+bc).double().sum(0).cpu().tolist(),'combined_correction_energy':float((cc[sl]+bc).square().sum())}
 if a.gate:
  fd=(norm(u.double()+.0001*b.double())-norm(u.double()-.0001*b.double()))/.0002;rel=float((fd-jac.double()).norm()/jac.double().norm());assert rel<1e-5,rel;geo['jacobian_fd_relative_error']=rel;geo['jacobian_fd_step']=.0001;geo['jacobian_fd_reference_dtype']='float64'
 conditions={'random_rowspace_reader':random_scalar[:,None]*random_reader['reader_output'],'constant_reader':constant_reader,'reader_residual':c-constant_reader,'svd1':svd1,'native':torch.zeros_like(b),'fusion':c,'fusion_mean':mu,'fusion_centered':c-mu,'bias':b,'bias_half':.5*b,'bias_double':2*b,'negative_bias':-b,'cross_bias_norm_matched':bo,'combo':cc+bc,'combo_bias_only':bc,'combo_residual_only':cc,'radial_bias':radial,'tangent_bias':tangent}
 for seed in [10,11,12]:
  rng=torch.Generator(device='cuda').manual_seed(seed);perm=torch.randperm(2560,generator=rng,device='cuda');sign=torch.randint(0,2,(2560,),generator=rng,device='cuda')*2-1;conditions['permuted_bias_'+str(seed)]=b[perm]*sign
 scores={}
 for name,delta in conditions.items():
  def hook(mod,args,out,delta=delta):return (out.float()+delta).to(out.dtype)
  handle=model.draft_model.fc.register_forward_hook(hook)
  try:scores[name]=score(model,row,x['h'],check=a.gate)
  finally:handle.remove()
 out.append({'group_id':row['group_id'],'conditions':scores,'geometry':geo});print('CAUSAL',DOMAIN,len(out),len(paths),flush=True)
put(R/('validation' if a.gate else 'results')/(DOMAIN+'.json'),dict(passed=True,rows=out,geometry=geometry,seconds=time.perf_counter()-t,reader_calibration=reader_info,random_reader_calibration=random_info,source_checkpoints={k:sha(S/'modules'/DOMAIN/k/'final.pt') for k in ['bias','fusion_r56','bias_fusion']},counterfactual_fixed_prefix=True))
