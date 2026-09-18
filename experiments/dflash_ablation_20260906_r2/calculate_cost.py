"""Measured compute plus explicit evaluation/I/O sensitivity; not a promised ETA."""
import json,math
from pathlib import Path
R=Path(__file__).resolve().parent
inputs=json.loads((R/'setup/cost_inputs.json').read_text());p=inputs['positions']
rates={}
for w in [0,1]:
 for row in json.loads((R/f'setup/cost_probe_{w}.json').read_text()):
  s=row['spec'];rates[(s['interface'],s['fusion'],s['order'])]=row['seconds_per_position']
lengths=[512,1024,2048,4096];orders=['linear','pre','post']
initial={k:0 for k in ['C','E','H']}
for l in lengths:
 for f in ['added','replacement']:
  for o in orders:initial['C']+=3*p[f'{l}:4096']*rates['C',f,o]
 for o in orders:
  initial['E']+=3*(p[f'{l}:4096']+4096*4)*rates['E','added',o]
  initial['H']+=3*(4096*30)*rates['H','added',o]
extra_low=extra_high=0
for l in lengths:
 for n in [1024,8192,16384]:
  cr=[v for (k,f,o),v in rates.items() if k=='C'];er=[rates['E','added',o] for o in orders];hr=[rates['H','added',o] for o in orders]
  extra_low+=3*(p[f'{l}:{n}']*min(cr)+(p[f'{l}:{n}']+n*4)*min(er)+n*30*min(hr))
  extra_high+=3*(2*p[f'{l}:{n}']*max(cr)+(p[f'{l}:{n}']+n*4)*max(er)+n*30*max(hr))
# Existing 128-prompt,2048-cap measured request-wall totals.
mapped=473.9322859426029;live=688.535922;controls=1512.625351+274.778372+2708.196972+516.534833
fast_seconds=2*(88*mapped+24*live)+controls
average_good=(88*mapped+24*live)/112
scenarios=[]
for fraction in [0,.10,.25]:
 weak_passes=round(224*fraction)
 bounds=[]
 for tps in [35,25]:
  evaluation=fast_seconds+weak_passes*(124684/tps-average_good)
  # Shared head capture, training I/O/checkpointing, exports, engine startup/warmup,
  # and stage imbalance: explicit planning allowance, not direct benchmark claims.
  bounds.append(evaluation/7200)
 scenarios.append({'weak_variant_fraction':fraction,'weak_passes':weak_passes,'evaluation_only_two_gpu_hours':[round(x,2) for x in bounds],'total_two_gpu_wall_hours_with_3_to_7_hour_allowance':[round(bounds[0]+3,1),round(bounds[1]+7,1)]})
result={'initial_unique_fits':48,'total_unique_fits_range':[84,96],'adapted_variants':112,'dev_passes_128_prompts':112,'eval_passes_128_prompts':116,'total_prompt_evaluations':228*128,'warmed_training_compute_gpu_hours_range':[(sum(initial.values())+extra_low)/3600,(sum(initial.values())+extra_high)/3600],'initial_training_compute_gpu_hours_by_interface':{k:v/3600 for k,v in initial.items()},'new_head_capture_prefix_tokens_train':sum(inputs['prefix_tokens'].values()),'successful_pipeline_evaluation_gpu_hours':fast_seconds/3600,'scenarios':scenarios,'recommended_wall_budget_hours':48,'planning_range_wall_hours':[30,60],'assumptions':['Two GPUs available throughout; scheduler queue delays excluded','Three training epochs; early stopping could reduce cost','Feature extraction already completed and excluded','Good variants extrapolated from previous128-prompt2048-cap measurements','Weak variants modeled at25–35 output tokens/s with124684 output tokens/pass; not an observed full-sweep outcome','3–7 wall hours allowance for head capture, I/O, training, exports, startup/warmup and stage imbalance; I/O depends on page-cache and filesystem contention','Eight-example validation timing is not scaled as full-dataset training time','Full2048-token outputs can differ in BF16; actual token counts/acceptance determine time'],'launched':False}
(R/'setup/cost_estimate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':pass
