"""Generate staged commands only; no experiments or submissions."""
from pathlib import Path
import argparse,json,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',default=str(R/'setup/probe_tasks.json'));a=p.parse_args();tasks=[]
for d in ['math','kicad','nanocoder']:
 checkpoint=f'experiments/dflash_auf32_20260912/modules/{d}_maps_full/maps_full/final.pt'
 summary=ROOT/Path(checkpoint).parent/'summary.json';fit=json.loads(summary.read_text())['training_seconds']
 native='model_staging/dflash_qwen3_4b/draft';source='experiments/dflash_fivew_probes_20260912'
 cal=f'experiments/dflash_ready_20260913/calibration/{d}.pt'
 tasks.append(dict(domain=d,stage='calibration',command=['python',f'{R.relative_to(ROOT)}/capture_pairs.py','--config',f'{R.relative_to(ROOT)}/setup/qwen4b.json','--domain',d,'--features',f'experiments/dflash_decay32_20260912/features/{d}','--out',cal]))
 tasks.append(dict(domain=d,stage='geometry',command=['python',f'{source}/probes.py','geometry','--native',native,'--checkpoint',checkpoint,'--calibration',cal,'--out',f'{R.relative_to(ROOT)}/results/{d}_geometry.json']))
 variants=[('full',{}),('native',{}),('reparameterized',{})]
 variants += [(kind,{'rank':rank}) for kind in ['whole_rank','delta_rank'] for rank in [1,2]]
 variants += [('leave_out',{'layer':i}) for i in range(5)]
 variants += [('full',{'hook':h}) for h in ['native','full','radial','perpendicular']]
 variants += [('strength',{'alpha':x}) for x in [.5,1.5,2.]]
 variants += [('full',{'source_bank':other}) for other in ['math','kicad','nanocoder'] if other!=d]
 variants += [(kind,{'rank':2,'needs_calibration_rank':True}) for kind in ['fusion_top','fusion_complement','shift_top','shift_complement']]
 for index,(kind,opts) in enumerate(variants):
  name=f'{d}_{index}_{kind}';out=f'{R.relative_to(ROOT)}/exports/{name}';ck=checkpoint
  if 'source_bank' in opts:ck=ck.replace(d+'_maps_full',opts['source_bank']+'_maps_full')
  ownfit=json.loads((ROOT/Path(ck).parent/'summary.json').read_text())['training_seconds']
  export=['python',f'{source}/probes.py','export','--native',native,'--checkpoint',ck,'--kind',kind,'--training-seconds',str(ownfit),'--out',out]
  for k in ['rank','layer','alpha','hook']:
   if k in opts:export.extend(['--'+k,str(opts[k])])
  if kind.startswith('shift_'):export.extend(['--projector',f'{R.relative_to(ROOT)}/results/{d}_geometry.pt'])
  evalcmd=['bash',f'{R.relative_to(ROOT)}/run.sh','dflash','--config',f'{R.relative_to(ROOT)}/setup/qwen4b.json','--domain',d,'--probe-export',out,'--methods','probe','--suite',name,'--phase','gate']
  tasks.append(dict(domain=d,stage='intervention',name=name,options=opts,export=export,gate=evalcmd,full=evalcmd[:-1]+['full'],requires_manual_geometry_selection=opts.get('needs_calibration_rank',False)))
Path(a.out).write_text(json.dumps({'status':'prepared; no launch','tasks':tasks,'adaptive':'whole/delta ranks4..2560 generated only after rank1/2 and geometry review; threshold98% retained latency reduction, not energy','optimization':'capture true AUF effective-fusion gradient with capture_gradient.py; optimization.py compares zero-moment Adam parameterizations; additional fitting conditional'},indent=2))
print(len(tasks),'staged tasks')
