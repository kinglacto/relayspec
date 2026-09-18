from common import *
import numpy as np
x=json.loads((R/'results/math.json').read_text())['results'];parent=R.parent/'dflash_lora_rank_20260907'
def rows(folder):
 paths=sorted(folder.glob('*part*.json')) or sorted(folder.glob('*.json'))
 return {x['group_id']:x for p in paths for x in json.loads(p.read_text())['rows']}
out={}
for target in ['base','adapted']:
 for kind in ['fusion_r56','draft_r3']:
  b=rows(R/f'measurements/mathfull_{target}_base_{kind}');a=rows(parent/f'measurements/confirmation_{target}_full_{kind}');assert b.keys()==a.keys()
  keys=sorted(a);av=np.array([a[k]['seconds'] for k in keys]);bv=np.array([b[k]['seconds'] for k in keys]);ii=np.random.default_rng(20260908).integers(0,128,(10000,128));ratios=av[ii].sum(1)/bv[ii].sum(1)
  out[target+'_'+kind]={'base_trained_speedup_over_adapted_trained':float(av.sum()/bv.sum()),'paired_prompt_bootstrap95':np.quantile(ratios,[.025,.975]).tolist(),'acceptance_base_minus_adapted':x[target]['base_'+kind]['acceptance']-x[target]['adapted_'+kind]['acceptance']}
put(R/'results/math_analysis.json',{'training_target_comparison':out,'interpretation':'Little observed target-specific advantage on this workload. One seed with reused control timing; not equivalence proof. Base and adapted teachers generated different continuations so feature versus label effects are not separated.'})
print(json.dumps(out,indent=2))
