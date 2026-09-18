"""Preserve stopped-study measurements separately; does not launch or resume jobs."""
from pathlib import Path
import json,statistics,hashlib
R=Path(__file__).resolve().parents[1]; out=R/'paper/data/stopped';out.mkdir(parents=True,exist_ok=True)
records=[]; hashes={}
patterns=[('Scaling timing repeats','experiments/dflash_transformers_20260912/measurements/*frontier_repeat*.json'),('KiCad mechanisms','experiments/dflash_ready_20260913/measurements/kicad*.json')]
patterns.append(('KiCad resumed mechanisms','experiments/dflash_ready_20260913/resume20260916/measurements/*.json'))
for study,pat in patterns:
 for p in sorted(R.glob(pat)):
  x=json.loads(p.read_text());rel=str(p.relative_to(R));hashes[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
  for method,rs in x.get('methods',{}).items():
   if not isinstance(rs,list):continue
   scalar=[]
   for row in rs:
    v={k:y for k,y in row.items() if k not in ['output_ids','text','output_text','prompt','input_ids']}
    v['generated_tokens']=len(row.get('output_ids',[]));scalar.append(v)
   tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rs) if rs else None
   seconds=sum(r['seconds'] for r in rs)
   records.append(dict(study=study,source=rel,domain=x.get('domain'),phase=x.get('phase'),method=method,complete_file=x.get('complete',False),prompts=len(rs),mean_tps=tps,seconds=seconds,rows=scalar))
(out/'measurements.json').write_text(json.dumps({'records':records,'source_sha256':hashes},indent=2))
lines=['# Stopped studies: retained measurements','', 'These are deliberately excluded from the paper. Nothing here is a request to resume jobs. Original raw files remain at the linked paths; `paper/data/stopped/measurements.json` preserves every per-request scalar metric, token count and source hash. Partial cohorts are descriptive only and must not be compared as full 128-prompt benchmarks.','', '## Scaling timing repeats','', 'The original 96-cell scaling study is complete and remains in the paper. This separate optional repeat study was stopped; KiCad jobs 33716/33717 were cancelled. Completed GSM8K/NanoCoder repeats are retained here as well.','', '| Domain | Repeat | Method | Mean TPS | Gain vs native | 95% CI | Fit min |','|---|---:|---|---:|---:|---|---:|']
for x in json.loads((R/'experiments/dflash_scaling_decay_20260913/results/frontier_repeats.json').read_text()):
 lines.append(f"| {x['domain']} | {x['repeat']} | {x['method']} | {x['mean_tps']:.3f} | {x['gain_pct']:+.3f}% | {x['ci95'][0]:.3f}–{x['ci95'][1]:.3f} | {x['training_seconds']/60:.3f} |")
lines+=['','## KiCad mechanisms','', 'All KiCad mechanism outputs, including completed interventions and offline geometry, are reserved here. The canonical fit used 4,096 examples, 32 anchors, one epoch, five full matrices and AUF; 32,768,000 parameters, 319.25 seconds on two GPUs. Evaluation used 128 prompts, an 8,192-token cap and Transformers. Whole-map truncation and identity-preserving correction truncation are different interventions.','', '| Intervention | Mean TPS | Gain vs native | Acceptance | Retained latency reduction |','|---|---:|---:|---:|---:|']
for x in json.loads((R/'experiments/dflash_ready_20260913/results/probes.json').read_text()):
 if x['domain']=='kicad':lines.append(f"| {x['intervention']} | {x['mean_rollout_tps']:.3f} | {x['gain_pct_vs_native']:+.3f}% | {x.get('acceptance',x.get('acceptance_length')):.3f} | {x['retained_latency_reduction']:.3f} |")
g=R/'experiments/dflash_ready_20260913/results/kicad_geometry.json';(out/'kicad_geometry.json').write_bytes(g.read_bytes());geo=json.loads(g.read_text())
lines+=['',f"Offline paired-feature geometry: {geo['tokens']} positions; radial correction-energy fraction {geo['radial_energy_fraction']:.6f}; RMSNorm Jacobian relative error {geo['jacobian_relative_error']:.6f}; shift cosine {geo['shift_cosine_mean']:.6f}, shuffled {geo['shift_cosine_shuffled']:.6f}. Full singular spectra, overlaps and provenance: [geometry](experiments/dflash_ready_20260913/results/kicad_geometry.json).",'', '## Every captured file and partial cohort','', 'File completeness is the worker flag, not proof of a full 128-prompt intervention: sharded workers can complete 16 prompts. Counts below must be assembled by prompt identity before resuming. Gate measurements are retained separately from full evaluations.','', '| Study | Method | Prompts in file | File complete | Mean TPS | Timed seconds | Raw file |','|---|---|---:|---|---:|---:|---|']
for x in records:
 lines.append(f"| {x['study']} | {x['method']} | {x['prompts']} | {x['complete_file']} | {'' if x['mean_tps'] is None else format(x['mean_tps'],'.3f')} | {x['seconds']:.2f} | [{Path(x['source']).name}]({x['source']}) |")
lines+=['','## Resume pointers','', '- Scaling repeat definitions: `experiments/dflash_scaling_decay_20260913/setup/frontier_repeats.json`; do not rerun completed original scaling cells.', '- KiCad task/cancellation inventory: `experiments/dflash_ready_20260913/setup/probe_tasks.json` and `cancelled_kicad_probes.json`.', '- Preserve raw prompt IDs and complete records; resume only missing IDs with the same checkpoint, timing contract and method order. Do not overwrite existing results.', '- A100 and DGX Spark are deferred, not partially measured studies; no results are invented for them.','']
# Merge by identity for the final stopped-state inventory; never overwrite raw artifacts.
resume=R/'experiments/dflash_ready_20260913/resume20260916'
if (resume/'STOPPED').exists():
 inv=json.loads((resume/'inventory.json').read_text());new_count=0;table=[];merged_records={}
 for name,missing in inv['remaining'].items():
  byid={};added=0
  for folder in [resume.parent/'measurements',resume/'measurements']:
   for p in sorted(folder.glob(f'kicad_bfloat16_full_{name}_part*.json')):
    for row in json.loads(p.read_text())['methods']['probe']:
     assert row['group_id'] not in byid,(name,row['group_id'])
     byid[row['group_id']]=row
     if folder==resume/'measurements':added+=1
  rs=list(byid.values());new_count+=added;n=len(rs);complete=n==128
  rate=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rs) if complete else None
  lens=[v for r in rs for v in r['acceptance_lengths']];acc=sum(lens)/len(lens) if complete else None
  table.append(f"| {name} | {128-len(missing)} | {added} | {n}/128 | {'Complete' if complete else 'Partial' if n else 'Not started'} | {f'{rate:.3f}' if complete else '—'} | {f'{acc:.3f}' if complete else '—'} |")
  merged_records[name]=dict(prompts=n,complete=complete,new_prompts=added,mean_tps=rate,acceptance=acc)
 (resume/'stopped_summary.json').write_text(json.dumps(dict(status='stopped_by_user',new_prompt_evaluations=new_count,missing_at_resume=2999,interventions=merged_records),indent=2))
 block=['','## Final stop — 16 September 2026','',f'All eight running workers and all eight queued follow-on jobs (34625–34640) were cancelled by explicit user request. The local monitor was stopped. **{new_count}/2,999 missing prompt evaluations were completed during this resume.** No jobs are authorized to restart. All 17 new small gates completed (34 requests); these are not benchmark measurements.','', 'The table combines retained original rows and resumed rows by unique prompt ID. Complete cohorts have TPS and pooled acceptance; partial cohorts have counts only. Four previously complete interventions (full mapper, native, reparameterized, whole-map rank 1) were not rerun. The remaining legacy tables below preserve their earlier snapshot; use this table for the stopped intervention counts.','', '| Intervention | Previously saved | Newly saved | Total | Status | Mean TPS (complete only) | Acceptance (complete only) |','|---|---:|---:|---:|---|---:|---:|']+table+['','Raw resumed outputs and source metadata: `experiments/dflash_ready_20260913/resume20260916/measurements/`. Merge inventory: `stopped_summary.json`; job receipts: `launches.json`. Complete merged cohorts are also retained under `merged/`. These stopped-study results remain excluded from the papers.','']
 lines[4:4]=block
(R/'incomplete.md').write_text('\n'.join(lines));print(len(records),'file/method records preserved')
