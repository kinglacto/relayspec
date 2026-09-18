"""Paired-token representation geometry, gradient alignment and causal interventions."""
from pathlib import Path
import sys,argparse,time
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'dflash_coding_diagnosis_20260909'))
from probe_model import *
p=argparse.ArgumentParser();p.add_argument('--domain',choices=DOMAINS,required=True);p.add_argument('--gate',action='store_true');a=p.parse_args();d=DOMAINS.index(a.domain)
model,F0=build();all_factors=[factors(i) for i in range(4)];A,B=all_factors[d];weight=model.draft_model.hidden_norm.weight.float();epsilon=model.draft_model.config.rms_norm_eps

def norm(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+epsilon)*weight

def cosine(x,y):return (x*y).sum(-1)/(x.norm(dim=-1)*y.norm(dim=-1)).clamp_min(1e-20)
# Training-only calibration, never fitted on evaluation states.
train_paths=sorted((ROOT/'experiments'/FAMILIES[d]/'features/full').glob('*.pt'));count=2 if a.gate else 32
selected=[train_paths[i] for i in torch.linspace(0,len(train_paths)-1,count).round().long().tolist()];total=torch.zeros(2560,device='cuda',dtype=torch.float64);num=0
for path in selected:
 shard=torch.load(path,weights_only=True,mmap=True);h=shard['features'][0].cuda().float();c=(h@A.T)@B.T;total+=c.double().sum(0);num+=len(h)
mu=(total/num).float();put(OUT/'setup'/f'mean_{a.domain}{"_gate" if a.gate else ""}.json',{'source_rows':count,'source_tokens':num,'source_shards':[str(p) for p in selected],'mean':mu.tolist(),'region':'all prompt+response positions in first row of uniformly spaced training shards'})
paths=sorted((R/'features'/('adapted_'+a.domain+('_gate' if a.gate else ''))).glob('*.pt'));assert len(paths)==(2 if a.gate else 32)
rows=[];start=time.perf_counter()
for path in paths:
 saved=torch.load(path,weights_only=True,mmap=True);row=saved['row'];h=saved['h'].cuda().float();basepath=OUT/'features'/('base_'+a.domain+('_gate' if a.gate else ''))/path.name;base=torch.load(basepath,weights_only=True,mmap=True);assert base['row']['full_ids']==row['full_ids'] and base['row']['group_id']==row['group_id'];hb=base['h'].cuda().float()
 u=h@F0.T;ub=hb@F0.T;t=u-ub;c=(h@A.T)@B.T;parallel=(c*t).sum(-1,keepdim=True)/t.square().sum(-1,keepdim=True).clamp_min(1e-20)*t;perp=c-parallel
 assert torch.allclose(parallel+perp,c,atol=1e-5,rtol=1e-5)
 tn=norm(u)-norm(ub);cn=norm(u+c)-norm(u);radial=(c*u).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u
 regions={}
 for region,sl in [('prompt',slice(0,len(row['prompt_token_ids']))),('response',slice(len(row['prompt_token_ids']),None))]:
  z=c[sl];shift=t[sl];regions[region]={'positions':len(z),'correction_energy':float(z.square().sum()),'target_shift_energy':float(shift.square().sum()),'base_fusion_energy':float(u[sl].square().sum()),'cosine_raw_mean':float(cosine(z,shift).mean()),'cosine_after_norm_mean':float(cosine(cn[sl],tn[sl]).mean()),'projection_energy_fraction':float(parallel[sl].square().sum()/z.square().sum()),'radial_energy_fraction':float(radial[sl].square().sum()/z.square().sum()),'normalized_shift_energy_ratio':float((norm(u[sl]+z)-norm(ub[sl])).square().sum()/tn[sl].square().sum()),'sum_correction':z.double().sum(0).cpu().tolist()}
 conditions={};interventions={'native':torch.zeros_like(c),'own':c,'negative':-c,'parallel':parallel,'perpendicular':perp,'undo_target_shift':-t,'constant':mu[None].expand_as(c),'centered':c-mu}
 for i,(Ai,Bi) in enumerate(all_factors):
  if i!=d:interventions['cross_'+DOMAINS[i]]=(h@Ai.T)@Bi.T
 for seed in [10,11,12]:
  g=torch.Generator(device='cuda').manual_seed(seed);perm=torch.randperm(2560,generator=g,device='cuda');sign=torch.randint(0,2,(2560,),generator=g,device='cuda')*2-1;interventions['signed_permutation_'+str(seed)]=c[:,perm]*sign
 for name,correction in interventions.items():
  def alter(mod,args,out,correction=correction):return (out.float()+correction[None]).to(out.dtype)
  hook=model.draft_model.fc.register_forward_hook(alter)
  try:conditions[name]=score(model,row,saved['h'],check=a.gate and name=='native')
  finally:hook.remove()
 # Native-loss gradient with respect to the pre-normalization fusion output.
 captured=[]
 def grad_hook(mod,args,out):
  out=out.detach().float().requires_grad_(True);captured.append(out);return out
 hook=model.draft_model.fc.register_forward_hook(grad_hook)
 try:
  grad_score=score(model,row,saved['h'],gradient=True);g=captured[0].grad[0].float();assert torch.isfinite(g).all()
 finally:hook.remove()
 gradient={'native_loss_with_fp32_fusion_output':grad_score['loss'],'directional_derivative_correction':float((g*c).sum()),'directional_derivative_target_shift':float((g*t).sum()),'cosine_negative_gradient_correction':float((-g*c).sum()/(g.norm()*c.norm()).clamp_min(1e-20))}
 if a.gate:
  checks=[]
  for step in [.05,.1]:
   values=[]
   for sign in [-1,1]:
    def fd_hook(mod,args,out,sign=sign,step=step):return out.float()+sign*step*c[None]
    hook=model.draft_model.fc.register_forward_hook(fd_hook)
    try:values.append(score(model,row,saved['h'])['loss'])
    finally:hook.remove()
   checks.append({'step':step,'loss_minus':values[0],'loss_plus':values[1],'central_difference':(values[1]-values[0])/(2*step)})
  gradient['finite_difference_checks']=checks
 rows.append({'group_id':row['group_id'],'regions':regions,'gradient':gradient,'conditions':conditions})
 print('INTERPRET',a.domain,len(rows),len(paths),flush=True)
put(OUT/('validation' if a.gate else 'results')/f'interpret_{a.domain}.json',{'passed':True,'domain':a.domain,'rows':rows,'seconds':time.perf_counter()-start,'target_shift_definition':'F0(h_adapted-h_base) on identical adapted-target token prefixes; CS combines fine-tuning and INT4-vs-BF16 effects','mean_source_tokens':num,'mean_source_rows':count,'counterfactuals_not_deployment':True})
