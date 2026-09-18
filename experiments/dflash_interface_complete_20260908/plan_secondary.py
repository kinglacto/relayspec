"""Select follow-up seeds only after completed primary matched-budget evidence."""
from launch import *
import importlib.util

def main():
 metrics=json.loads((R/'results/primary_metrics.json').read_text());assert all(x['complete'] for x in metrics.values()) and len(metrics)==37
 # Low-rank replacement must survive both matched-budget and higher-rank comparisons.
 inferior=all(metrics[d+'/fusion_r50']['speedup_native']>1.10*max(metrics[d+'/maps_r30']['speedup_native'],metrics[d+'/maps_r112']['speedup_native'],metrics[d+'/maps_r30_random']['speedup_native']) for d in ['math','kicad'])
 decision={'replacement_clearly_inferior':inferior,'criterion':'fusion r50 is >10% faster than replacement r30, r112 and random-init r30 on each domain; all are full128 results','deployment_architectures':['fusion'] if inferior else ['fusion','maps'],'seed_scope':'KiCad fusion-r56 seeds43/44 plus compressed-r2; retained replacement gets matched r30/fusion50 seeds on both domains','note':'Full-map control has a different parameter budget; it remains reported even if low-rank replacements are pruned.'}
 (R/'results/selection.json').write_text(json.dumps(decision,indent=2)+'\n')
 # Importing build_graph would execute its primary graph construction; load only
 # reusable function definitions from its source before the top-level domain loop.
 ns={};exec((R/'build_graph.py').read_text().split("for domain in ['math','kicad']:")[0],ns)
 node=ns['node'];evaluation=ns['evaluation'];nodes=ns['nodes']
 for domain in ['math','kicad']:
  cal=f'calibrate_{domain}_native';node(cal,'python evaluate.py --variant native --tag probe_calibration --count 8',domain,minutes=30,evaluate=True);nodes[-1]['probe']={'domain':domain,'variant':'native','tag':'probe_calibration','count':8}
  stage=f'check_{domain}_bias_lr02'
  node(stage,'python check_bias_lr.py --kind bias',domain,minutes=5)
  # Training depends on a separate manual gate created after reviewing these checks.
 for seed in [43,44]:
  stage=f'fit_kicad_fusion_r56_s{seed}';tag=f'kicad_s{seed}'
  node(stage,f'torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag full --output-tag {tag} --epochs 3 --seed {seed}','kicad',2,25)
  evaluation('kicad','fusion_r56',stage,tag,f'fusion_r56_s{seed}')
  comp=f'compress_kicad_fusion_r56_s{seed}';node(comp,f'python compress_fusion.py --tag {tag}','kicad',minutes=5,deps=[stage]);evaluation('kicad','fusion_svd2',comp,tag,f'fusion_svd2_s{seed}')
 if not inferior:
  for domain in ['math','kicad']:
   for seed in [43,44]:
    for kind in ['maps_r30','fusion_r50']:
     stage=f'fit_{domain}_{kind}_s{seed}';tag=f'{domain}_s{seed}'
     node(stage,f'torchrun --standalone --nproc_per_node=2 train.py --kind {kind} --tag full --output-tag {tag} --epochs 3 --seed {seed}',domain,2,12 if domain=='math' else 25);evaluation(domain,kind,stage,tag,f'{kind}_s{seed}')
 (R/'setup/secondary_graph.json').write_text(json.dumps(nodes,indent=2)+'\n');print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
