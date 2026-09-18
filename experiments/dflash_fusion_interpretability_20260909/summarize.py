"""Descriptive paired activation geometry and fixed-prefix intervention effects."""
from pathlib import Path
import sys,json
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_coding_diagnosis_20260909'))
from summarize import summarize as summarize_scores

def main():
 records=[]
 for d in ['math','kicad','rust','cs']:
  x=json.loads((R/f'results/interpret_{d}.json').read_text());rows=x['rows'];regions={}
  for name in ['prompt','response']:
   rs=[r['regions'][name] for r in rows];n=sum(r['positions'] for r in rs);energy=sum(r['correction_energy'] for r in rs);shift=sum(r['target_shift_energy'] for r in rs);total=np.sum([r['sum_correction'] for r in rs],axis=0)
   regions[name]={'positions':n,'correction_to_target_shift_energy':energy/shift,'correction_to_native_fusion_energy':energy/sum(r['base_fusion_energy'] for r in rs),'mean_component_energy_fraction':float(np.dot(total,total)/n/energy),'mean_cosine_raw':sum(r['cosine_raw_mean']*r['positions'] for r in rs)/n,'mean_cosine_after_norm':sum(r['cosine_after_norm_mean']*r['positions'] for r in rs)/n,'parallel_energy_fraction':sum(r['projection_energy_fraction']*r['correction_energy'] for r in rs)/energy,'radial_energy_fraction':sum(r['radial_energy_fraction']*r['correction_energy'] for r in rs)/energy,'normalized_shift_ratio_mean_over_prompts':float(np.mean([r['normalized_shift_energy_ratio'] for r in rs]))}
  conditions={k:summarize_scores(rows,k) for k in rows[0]['conditions']};g=[r['gradient'] for r in rows]
  record={'domain':d,'rows':len(rows),'regions':regions,'conditions':conditions,'gradient':{'fraction_loss_descending':sum(z['directional_derivative_correction']<0 for z in g)/len(g),'mean_directional_derivative_correction':float(np.mean([z['directional_derivative_correction'] for z in g])),'mean_cosine_negative_gradient_correction':float(np.mean([z['cosine_negative_gradient_correction'] for z in g]))}}
  rng=np.random.default_rng(20260909);idx=rng.integers(0,len(rows),(10000,len(rows)));cis={}
  for key in conditions:
   ns=np.array([r['conditions'][key]['valid_tokens'] for r in rows]);ce=np.array([r['conditions'][key]['loss'] for r in rows]);native=np.array([r['conditions']['native']['loss'] for r in rows]);delta=((ce-native)*ns)[idx].sum(1)/ns[idx].sum(1)
   cis[key]=np.quantile(delta,[.025,.975]).tolist()
  record['paired_prompt_bootstrap_ce_change_vs_native_95']=cis
  records.append(record)
  print(d,'response geometry',regions['response']);print('CE', {k:round(z['ce'],4) for k,z in conditions.items()});print('gradient',record['gradient'])
 (R/'results/summary.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
