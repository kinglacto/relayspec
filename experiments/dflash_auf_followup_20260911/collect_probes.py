"""Aggregate fixed-prefix effects without treating them as live speedups."""
from common import *
import numpy as np,csv
results={};flat=[]
for domain in ['math','kicad','nanocoder']:
 x=json.loads((R/'results'/f'probe_{domain}.json').read_text());assert x['passed'] and len(x['rows'])==32
 metrics={}
 for condition in x['rows'][0]['conditions']:
  ce=[];correct=[];length=[];repairs=0;failures=0;regress=0;anchors=0;prefix_survival=np.zeros(15);available=np.zeros(15);margin=[];first_delta=[]
  for row in x['rows']:
   for b,native in zip(row['conditions'][condition]['anchors'],row['conditions']['native']['anchors']):
    valid=np.array(b['valid']);ok=np.array(b['correct']);base=np.array(native['correct']);m=np.array(b['target_margin']);v=valid.sum();assert np.array_equal(valid,native['valid'])
    ce.extend(np.array(b['ce'])[valid]);correct.extend(ok[valid]);margin.extend(m[valid]);length.append(int(np.array(b['prefix_match'])[valid].sum()));anchors+=1
    available+=valid;prefix_survival+=np.array(b['prefix_match'])*valid
    failures_at=np.flatnonzero(valid&~base);k=int(failures_at[0]) if len(failures_at) else int(v)
    regress+=int(not ok[:k].all())
    if k<v:
     failures+=1;repairs+=int(ok[:k+1].all());first_delta.append(float(m[k]-native['target_margin'][k]))
  metrics[condition]={'mean_ce':float(np.mean(ce)),'top1_fraction':float(np.mean(correct)),'fixed_prefix_draft_length':float(np.mean(length)),'labels':len(ce),'anchors':anchors,'native_first_failures':failures,'first_failure_repaired_with_prefix_preserved':repairs,'repair_fraction':repairs/max(1,failures),'native_accepted_prefix_regressed':regress,'regression_fraction':regress/anchors,'mean_target_margin':float(np.mean(margin)),'native_first_failure_margin_change':float(np.mean(first_delta)) if first_delta else None,'prefix_survival':(prefix_survival/anchors).tolist(),'position_availability':(available/anchors).tolist(),'training_seconds':0,'training_note':'diagnostic intervention; inherited checkpoint fitting time separately recorded'}
  flat.append({'domain':domain,'condition':condition,**{k:v for k,v in metrics[condition].items() if not isinstance(v,list)}})
 geometry={}
 for kind in ['individual','pooled']:
  g=[row['geometry'][kind] for row in x['rows']];n=sum(z['response_positions'] for z in g);total=np.sum([z['correction_sum'] for z in g],axis=0);energy=sum(z['correction_energy'] for z in g)
  geometry[kind]={'heldout_mean_energy_fraction':float(total@total/n/energy),'heldout_correction_mean':(total/n).tolist(),'training_mean_energy_fraction':x['geometry'][kind]['training_mean_energy_fraction'],'training_mean':x['geometry'][kind]['training_mean'],'weight_top2_energy_fraction':float(np.sum(np.array(x['geometry'][kind]['singular_values'][:2])**2)/np.sum(np.array(x['geometry'][kind]['singular_values'])**2))}
  predicted=[];actual_fixed=[];actual_margin=[];actual_repair=[]
  for row in x['rows']:
   cond=row['conditions']
   for n,plus,minus,full in zip(cond['native']['anchors'],cond[kind+'_epsilon_plus']['anchors'],cond[kind+'_epsilon_minus']['anchors'],cond[kind+'_full']['anchors']):
    fails=[j for j,(v,c) in enumerate(zip(n['valid'],n['correct'])) if v and not c]
    if not fails:continue
    j=fails[0]
    predicted.append(n['target_margin'][j]+(plus['native_competitor_margin'][j]-minus['native_competitor_margin'][j])/.02)
    actual_fixed.append(full['native_competitor_margin'][j]);actual_margin.append(full['target_margin'][j]);actual_repair.append(all(full['correct'][:j+1]))
  def corr(a,b):return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
  geometry[kind]['quantized_finite_difference']={'epsilon':.01,'native_failure_anchors':len(predicted),'predicted_vs_actual_fixed_competitor_margin_correlation':corr(predicted,actual_fixed),'predicted_vs_actual_max_competitor_margin_correlation':corr(predicted,actual_margin),'sign_prediction_accuracy_fixed_competitor':float(np.mean((np.array(predicted)>0)==(np.array(actual_fixed)>0))),'predicted_positive_but_not_prefix_repaired':int(np.sum((np.array(predicted)>0)&~np.array(actual_repair))),'scope':'BF16 finite difference, not exact Jacobian; fixed-competitor sign alone does not ensure entire prefix survives'}
  # Paired bootstrap resamples whole prefixes (not correlated token labels).
  native=[];full=[];mean=[]
  for row in x['rows']:
   def length(k):return np.mean([sum(b['prefix_match']) for b in row['conditions'][k]['anchors']])
   native.append(length('native'));full.append(length(kind+'_full'));mean.append(length(kind+'_mean'))
  ix=np.random.default_rng(42).integers(0,32,(10000,32));difference=np.array(full)-np.array(native)
  geometry[kind]['length_gain_ci95_prefix_bootstrap']=np.quantile(difference[ix].mean(1),[.025,.975]).tolist()
  denom=float(np.mean(difference));geometry[kind]['mean_retained_incremental_length_gain']=(float(np.mean(mean))-float(np.mean(native)))/denom if abs(denom)>1e-9 else None
 results[domain]={'metrics':metrics,'geometry':geometry,'probe_seconds':x['seconds'],'scope':'fixed actual-target prefixes, not live decoding','checkpoint_sha256':{k:v['checkpoint_sha256'] for k,v in x['geometry'].items()}}
# Pooled W is identical, but its input-conditioned mean correction may vary by domain.
cosines={}
for i,d in enumerate(results):
 for e in list(results)[i+1:]:
  a=np.array(results[d]['geometry']['pooled']['heldout_correction_mean']);b=np.array(results[e]['geometry']['pooled']['heldout_correction_mean']);cosines[d+'_'+e]=float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
put(R/'results/probe_summary.json',{'complete':True,'domains':results,'pooled_cross_domain_mean_cosines':cosines,'limitations':'32-prefix diagnostic sample; finite-difference controls quantized BF16; no throughput inference or theory claim from CE alone'})
with (R/'results/probe_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print('PROBES_COLLECTED',flush=True)
