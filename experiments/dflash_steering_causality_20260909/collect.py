from pathlib import Path
import json,csv,numpy as np
R=Path(__file__).resolve().parent;results={};allmetrics=[]
for domain in ['math','kicad']:
 x=json.loads((R/'results'/(domain+'.json')).read_text());assert x['passed'] and len(x['rows'])==32
 metrics={}
 for key in x['rows'][0]['conditions']:
  ce=[];correct=[];length=[];full=[]
  for r in x['rows']:
   for b in r['conditions'][key]['anchors']:
    v=np.array(b['valid']);c=np.array(b['correct']);ce.extend(np.array(b['ce'])[v]);correct.extend(c[v]);length.append(int(np.array(b['prefix_match'])[v].sum()))
    if v.all():full.append(bool(c.all()))
  metrics[key]={'ce':float(np.mean(ce)),'top1':float(np.mean(correct)),'fixed_prefix_draft_length':float(np.mean(length)),'all15_fraction':float(np.mean(full)),'labels':len(ce),'anchors':len(length)}
  allmetrics.append({'domain':domain,'condition':key,**metrics[key]})
 # Resample whole prefixes, preserving all correlated anchors/labels together.
 rng=np.random.default_rng(20260909);ix=rng.integers(0,len(x['rows']),(10000,len(x['rows'])))
 sums={};counts={}
 for key in metrics:
  pairs=[[(float(np.array(b['ce'])[np.array(b['valid'])].sum()),int(np.array(b['valid']).sum())) for b in row['conditions'][key]['anchors']] for row in x['rows']]
  sums[key]=np.array([sum(v for v,n in rr) for rr in pairs]);counts[key]=np.array([sum(n for v,n in rr) for rr in pairs])
 comparisons={}
 for key in metrics:
  assert np.array_equal(counts[key],counts['native'])
  delta=(sums['native'][ix].sum(1)-sums[key][ix].sum(1))/counts[key][ix].sum(1)
  comparisons[key]={'ce_reduction_vs_native':metrics['native']['ce']-metrics[key]['ce'],'ce_reduction_ci95':np.quantile(delta,[.025,.975]).tolist(),'retained_fusion_ce_gain':(metrics['native']['ce']-metrics[key]['ce'])/(metrics['native']['ce']-metrics['fusion']['ce'])}
  gap=(sums[key][ix].sum(1)-sums['fusion'][ix].sum(1))/counts[key][ix].sum(1)
  comparisons[key]['ce_excess_vs_fusion']=metrics[key]['ce']-metrics['fusion']['ce']
  comparisons[key]['ce_excess_vs_fusion_ci95']=np.quantile(gap,[.025,.975]).tolist()
 geometry=x['geometry'];n=sum(r['geometry']['response_positions'] for r in x['rows'])
 for name in ['reader','svd','random']:
  mean=sum(r['geometry'][name+'_scalar_sum'] for r in x['rows'])/n;var=sum(r['geometry'][name+'_scalar_square_sum'] for r in x['rows'])/n-mean**2
  geometry[name+'_heldout_mean']=mean;geometry[name+'_heldout_std']=max(0,var)**.5;geometry[name+'_heldout_cv']=max(0,var)**.5/max(abs(mean),1e-20)
 for name in ['fusion','combined']:
  s=np.sum([r['geometry'][name+'_correction_sum'] for r in x['rows']],axis=0);energy=sum(r['geometry'][name+'_correction_energy'] for r in x['rows']);geometry[name+'_mean_energy_fraction']=float((s@s)/n/energy)
 geometry['radial_min_scale']=min(r['geometry']['radial_min_scale'] for r in x['rows']);geometry['radial_sign_crossing_fraction']=sum(r['geometry']['radial_sign_crossing_fraction']*r['geometry']['response_positions'] for r in x['rows'])/n
 geometry['rms_linearization_error_median']=float(np.median([r['geometry']['rms_linearization_relative_error'] for r in x['rows']]))
 geometry['bias_radial_energy_mean']=float(np.average([r['geometry']['radial_bias_energy_fraction'] for r in x['rows']],weights=[r['geometry']['response_positions'] for r in x['rows']]))
 interactions=[]
 for r in x['rows']:
  c=r['conditions'];interactions.append(c['combo']['loss']-c['combo_bias_only']['loss']-c['combo_residual_only']['loss']+c['native']['loss'])
 results[domain]={'metrics':metrics,'paired_prefix_comparisons':comparisons,'geometry':geometry,'combo_loss_interaction_mean':float(np.mean(interactions)),'interaction_definition':'L(combo)-L(combo bias alone)-L(combo residual alone)+L(native), negative means superadditive reduction in this fixed-prefix loss','seconds':x['seconds'],'reader_calibration':x['reader_calibration'],'random_reader_calibration':x['random_reader_calibration']}
(R/'results/summary.json').write_text(json.dumps({'complete':True,'domains':results,'scope':'fixed-prefix interventions, no live throughput inferred'},indent=2)+'\n')
with (R/'results/metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(allmetrics[0]));w.writeheader();w.writerows(allmetrics)
print(json.dumps(results,indent=2))
