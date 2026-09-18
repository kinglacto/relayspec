"""Consolidate all completed Phase2 observations and stopped-stage inventory."""
import hashlib,json,re,statistics
from format_phase2 import format_report
from pathlib import Path
R=Path(__file__).resolve().parents[2];F=Path(__file__).resolve().parent;B=R/'experiments/dflash_phase2_20260913'
read=lambda p:json.loads(p.read_text())
# Preserve all known historical rows; replace a matching observation only with its raw full cohort.
records={}
def key(x):return (x['pair'],x.get('cell') or x.get('method'),str(x.get('probe')),x['task'])
for p in [B/'results/table.json',B/'results/standalone_all.json']:
 for x in read(p):records[key(x)]={**x,'source':str(p.relative_to(R)),'node':'historical'}
for cell in read(B/'results/t1_sweep.json'):
 for x in cell.get('results',{}).values():
  if isinstance(x,dict) and x.get('prompts')==128:records[key(x)]={**x,'source':'experiments/dflash_phase2_20260913/results/t1_sweep.json','node':'historical'}
summaries={}
roots=[B]+[F/'results'/node/'dflash_phase2_20260913' for node in ('node08','node09')]
for root in roots:
 for p in sorted((root/'runs').glob('*/summary.json')):
  d=read(p)
  if d.get('preflight_only') or not d.get('complete'):continue
  c=d.get('cell',{});name=c.get('id',p.parent.name) if isinstance(c,dict) else str(c)
  summaries[name]=(d,p)
raw={};partial=[]
for root in roots:
 for p in sorted((root/'measurements').glob('*.json')):
  d=read(p)
  if d.get('preflight'):continue
  node=next((x for x in p.parts if x in ('node08','node09')),'historical')
  raw[(p.name,node)]=(d,p,node)
# Remove older root duplicates when node snapshots exist for the same filename.
for k in list(raw):
 if k[1]=='historical' and any((k[0],n) in raw for n in ('node08','node09')):del raw[k]
replicas=[]
for d,p,node in raw.values():
 rows=d.get('rows',[])
 if not d.get('complete') or len(rows)!=128:
  if rows:partial.append({'file':p.name,'node':node,'saved_prompts':len(rows),'state':'stopped incomplete; excluded from final metrics'})
  continue
 assert len({x['id'] for x in rows})==128 and all(x['seconds']>0 for x in rows),p
 lengths=[n for x in rows for n in x.get('emitted_lengths',[])]
 x={k:d.get(k) for k in ('pair','cell','method','probe','task')}
 x.update(prompts=128,mean_tps=statistics.mean(len(y['output_ids'])/y['seconds'] for y in rows),mean_seconds=statistics.mean(y['seconds'] for y in rows),emitted_per_verification=statistics.mean(lengths) if lengths else 1,source=str(p.relative_to(R)),node=node)
 prev=records.get(key(x),{});x={**prev,**x}
 if x.get('cell') in summaries:
  s,_=summaries[x['cell']];x.update(fit_seconds=s.get('training_seconds'),fit_gpu_hours=s.get('training_gpu_hours'),trainable_parameters=s.get('trainable_parameters'),recipe=s.get('cell',{}).get('recipe'))
 if key(x) in records and records[key(x)].get('node') not in ('historical',node):replicas.append(x)
 else:records[key(x)]=x
def excluded_mse(name, recipe=None):
 return 'mse' in str(name).lower() and not any(c in str(name).lower() for c in ('mse50','mse100')) and (not recipe or recipe.get('anchors',32)==32)
records={k:v for k,v in records.items() if not excluded_mse(v.get('cell'),v.get('recipe'))}
replicas=[v for v in replicas if not excluded_mse(v.get('cell'),v.get('recipe'))]
summaries={k:v for k,v in summaries.items() if not excluded_mse(k,v[0].get('cell',{}).get('recipe'))}
partial=[v for v in partial if not excluded_mse(v['file'])]
rows=list(records.values())+replicas
controls={(x['pair'],x['task'],x['method']):x for x in rows if x.get('method') in ('ar','native') and not x.get('probe')}
for x in rows:
 for m in ('ar','native'):
  c=controls.get((x['pair'],x['task'],m))
  if c:x['ratio_'+m]=x['mean_tps']/c['mean_tps']
# Dedicated current reports retain detailed native-output comparisons and per-node probes.
parts=['# Phase 2 — results at the user-requested stop, 14 September 2026','',
'**Stopped.** The controller was terminated and allocations **33992 / 33993** were cancelled. No Phase 2 job remains running or queued for automatic resumption. Completed checkpoints and raw outputs are preserved. Partial cohorts below are not reported as 128-prompt results. The execution plan is in [phase2.md](phase2.md).', '',
'**Selected five-map recipe:** MSE50, **8,192 examples, three epochs, LR $10^{-3}$**, final checkpoint. The matching completed 16k MSE50 endpoint is retained. This is the practical five-map selection, not a claim that this backbone beats every trained native drafter. Loss comparisons use different learning rates and are recipe comparisons.', '',
'## Scope and completion', '',
'| Study | Completed at stop | Remaining status |','|---|---|---|',
'| T1 pruned 4k/8k recipe comparison | 8 fits × 4 tasks = 32 evaluations | Complete |',
'| T1 MSE50 16k endpoint | 4 tasks | Complete; existing fit reused |',
'| LoRA MSE50 / MSE100 | 3 domains each | Complete |',
'| T1 selected P2 architecture / loss | 10 fits × Math/Code = 20 evaluations | Complete |',
'| Native body r128 AUF / decay | 2 fits × 4 tasks = 8 evaluations | Complete |',
'| EAGLE standalone | 4 tasks | Complete |',
'| AR / native / initializer controls | 8 complete AR/native cohorts | 4 initializer cohorts stopped or unlaunched |',
'| Math mechanism study | Geometry and all 17 inference cohorts | Complete |',
'| Code mechanism confirmation | Unmodified parent, 128 prompts | 2 removals interrupted |',
'| T1 production serving | Mapped at 4 and 8 clients, 512 requests each | Other 18 cells interrupted or unlaunched |',
'| T2 / T3 / T4 | Earlier completed work inventoried below | Paused; no new runs |', '',
'## Reading the numbers', '',
'Performance tables are grouped by target/workload and sorted by **native throughput ratio, highest first**. The cross-workload recipe table uses its explicitly labeled geometric mean. Rows without a measured native reference are placed last within their group. Training, geometry and status tables have no speedup to rank. Probe tables additionally show a derived native TPS ratio; their original causal-control comparisons are preserved.', '',
'TPS means the arithmetic mean of per-request output tokens/second unless a table explicitly says aggregate. Native ratios use the unchanged native drafter with the same target. Acceptance includes the correction/bonus token. Fit time excludes feature capture, setup and evaluation; repeated task rows share a fit. A negative gain or ratio below one is a measured regression, not missing data.', '',
'**Output qualification:** completed current T1 DFlash variants match native DFlash on their full 128-prompt cohorts, but native versus AR exact agreement is only 41/128 Math, 62/128 GSM8K, 32/128 Code and 22/128 Chat. The small numerical checks do not explain every full-cohort disagreement. Thus standalone AR ratios below are descriptive timing ratios, not certified identical-output acceleration. Earlier historical rows and EAGLE do not inherit the current DFlash agreement certificate. Serving has its separate exact-output contract; matched AR/native full comparisons were stopped before completion.', '']
for name in ['method.md']:
 text=(F/name).read_text().replace('Results remain provisional until the outstanding full evaluations and output audits finish.','The user stopped remaining evaluations; only complete cohorts are reported.')
 parts += ['\n'.join('#'+l if l.startswith('#') else l for l in text.splitlines()),'']
for name in ['recipe_comparison.md','table.md','architecture.md','geometry.md','probes.md','probes_code.md','serving.md','lora_coverage.md']:
 text=(F/'results'/name).read_text();text=text.replace('pending','not completed at stop').replace('Pending','Not completed at stop')
 # All source result tables live deeper than the destination; their tables contain no required relative asset links.
 parts += ['\n'.join('#'+l if l.startswith('#') else l for l in text.splitlines()),'']
parts += ['## All MSE50 endpoints, including the reused 16k fit', '',
          '\n'.join('#'+l if l.startswith('#') else l for l in (R/'experiments/dflash_mse50_20260914/results/table.md').read_text().splitlines()), '']
parts += ['## All completed Phase 2 standalone observations (including earlier recipes)','',
'Each row is a complete 128-prompt cohort. This inventory retains earlier one-epoch, continuation, T3/T4 and later selected runs instead of silently replacing them. Method identifiers distinguish those recipes; `_a32` denotes the token-objective anchor setting. The selected reports above give the current comparisons in a more compact form. Identical named cohorts copied between roots are deduplicated; distinct node repetitions are retained.', '',
'| Pair/task | Run or control | Node | Mean TPS | × native | Descriptive AR ratio | Acceptance | Fit min | Parameters |',
'|---|---|---|---:|---:|---:|---:|---:|---:|']
fmt=lambda x: '—' if x is None else f'{x:.4f}'
for x in sorted(rows,key=lambda x:(str(x['pair']),str(x['task']),-x['mean_tps'],str(x.get('cell')),x['node'])):
 name=x.get('cell') or x.get('method');probe=x.get('probe');name=str(name)+((' / '+str(probe)) if probe else '')
 parts.append(f"| {x['pair']}/{x['task']} | `{name}` | {x['node']} | {x['mean_tps']:.4f} | {fmt(x.get('ratio_native'))} | {fmt(x.get('ratio_ar'))} | {x['emitted_per_verification']:.4f} | {fmt(x['fit_seconds']/60 if x.get('fit_seconds') is not None else None)} | {x.get('trainable_parameters') or '—'} |")
parts+=['','## Completed fits, including fits without completed evaluation','',
'Fit identifiers preserve exact architecture/loss/size recipes. No inference result is inferred from a completed fit. Times for resumed fits follow each saved summary; do not sum repeated source/continuation training to estimate total allocation cost.', '',
'| Fit | Examples | Epochs | LR | Updates | Fit min | GPU h | Setup / initialization / export seconds |','|---|---:|---:|---:|---:|---:|---:|---|']
for name,(s,p) in sorted(summaries.items()):
 recipe=s.get('cell',{}).get('recipe',{})
 parts.append(f"| `{name}` | {s.get('examples','—')} | {recipe.get('epochs','—')} | {recipe.get('lr','—')} | {s.get('updates','—')} | {fmt(s.get('training_seconds',0)/60)} | {fmt(s.get('training_gpu_hours'))} | {' / '.join(fmt(s.get(k)) for k in ('model_setup_seconds','interface_initialization_seconds','export_seconds'))} |")
parts+=['','## Interrupted or partial standalone outputs','',
'Preserved for inspection only. Saved counts are progress, not completed benchmark results.', '',
'| Artifact | Node | Saved prompts | State |','|---|---|---:|---|']
for x in sorted(partial,key=lambda x:(x['file'],x['node'])):parts.append(f"| `{x['file']}` | {x['node']} | {x['saved_prompts']} | {x['state']} |")
parts+=['','## Plots and evidence','',
'![Recipe scaling](experiments/dflash_mse100_20260914/results/figures/recipe_scaling.svg)','',
'![Recipe fitting cost](experiments/dflash_mse100_20260914/results/figures/recipe_cost.svg)','',
'![Math interventions](experiments/dflash_mse100_20260914/results/figures/math_interventions.svg)','',
'[Full output audit](experiments/dflash_mse100_20260914/results/standalone_output_agreement.md) · [Acceptance distribution](experiments/dflash_mse100_20260914/results/selected_acceptance_distribution.csv) · [Serving acceptance distribution](experiments/dflash_mse100_20260914/results/serving_acceptance_distribution.csv) · [Stopped stage inventory](experiments/dflash_mse100_20260914/validation/user_stop.json) · [Execution plan](phase2.md)', '',
'No missing measurements have been extrapolated. Native-relative timing runs are single passes, not repeated-run confidence intervals. Dataset/public-revision and full AR-equivalence limitations remain as stated above. No restart is authorized by this report.','']
(R/'phase2_results.md').write_text(format_report('\n'.join(parts)))
(F/'results/phase2_all_standalone.json').write_text(json.dumps(rows,indent=2)+'\n')
manifest={'status':'stopped by user','complete_standalone_observations':len(rows),'complete_fit_summaries':len(summaries),'partial_artifacts':len(partial),'phase2_sha256':hashlib.sha256((R/'phase2_results.md').read_bytes()).hexdigest(),'source_files':sorted({x['source'] for x in rows})}
(F/'results/phase2_stop_report.json').write_text(json.dumps(manifest,indent=2)+'\n')
print({k:v for k,v in manifest.items() if k != 'source_files'})
