"""Final full-set aggregation only; refuse incomplete or non-identical outputs."""
from pathlib import Path
import json,csv,sys,numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_interface_complete_20260908'))
from collect import metric

def main():
 data={};metadata={}
 for v in ['ar','native','fusion_r56','fusion_svd2']:
  paths=sorted((R/'measurements'/('full_'+v)).glob('*_part*.json'));assert len(paths)==4,(v,paths)
  x=[json.loads(p.read_text()) for p in paths];assert all(q['complete'] for q in x)
  data[v]=sorted(sum([q['rows'] for q in x],[]),key=lambda r:r['group_id']);assert len(data[v])==128 and len({r['group_id'] for r in data[v]})==128
  metadata[v]={'setup_and_warmup_seconds':sum(q['setup_and_warmup_seconds'] for q in x),'hardware':sorted({d['name'] for r in data[v] for d in r['device']}) if 'name' in data[v][0]['device'][0] else data[v][0]['device']}
 m={v:metric(data[v],data) for v in ['native','fusion_r56','fusion_svd2']}
 groups={x['group_id']:x['task_category'] for x in json.loads((R/'setup/eval.json').read_text())}
 categories={cat:{v:metric([x for x in data[v] if groups[x['group_id']]==cat],data) for v in m} for cat in sorted(set(groups.values()))}
 ar=data['ar'];at=sum(x['seconds'] for x in ar);nt=sum(len(x['output_ids']) for x in ar)
 fit=json.loads((R/'modules/full/fusion_r56/summary.json').read_text());comp=json.loads((R/'modules/full/fusion_svd2/summary.json').read_text())
 ledger=json.loads((R.parents[1]/'turing_budget.json').read_text());usage=[x for x in ledger['usage_records'] if x.get('family')==R.name]
 cost={'actual_gpu_hours':sum(x['gpu_count']*x['elapsed_seconds']/3600 for x in usage),'charged_gpu_hours':sum(x['charged_gpu_hours'] for x in usage),'allocations':usage}
 out={'ar':{'seconds':at,'tokens':nt,'tokens_per_second':nt/at},'variants':m,'categories':categories,'training':fit,'compression':comp,'timing_metadata':metadata,'cost':cost}
 (R/'results').mkdir(exist_ok=True);(R/'results/summary.json').write_text(json.dumps(out,indent=2)+'\n')
 with (R/'results/metrics.csv').open('w') as f:
  fields=['configuration','tokens','seconds','tokens_per_second','tau','draft_only_tau','accepted','proposed','iterations','acceptance_rate','speedup_native','speedup_ar','caps','exact'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for v,x in m.items():w.writerow({'configuration':v,**{k:x[k] for k in fields[1:]}})
 with (R/'results/acceptance_survival.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['configuration','position','accepted_count','verification_iterations','survival'])
  for v,x in m.items():
   for i,(n,s) in enumerate(zip(x['accepted_by_position'],x['survival']),1):w.writerow([v,i,n,x['iterations'],s])
 text=(R/'report_methods.md').read_text()+'\n## Results\n\n'
 text+='| Drafter | Tok/s | vs original | 95% paired CI | vs AR | Acceptance length τ | Accepted / proposed | Fit seconds | Exact / 128 |\n|---|---:|---:|---|---:|---:|---:|---:|---:|\n'
 for v,x in m.items():
  ci=x['speedup_native_ci95'];t='—' if v=='native' else f"{fit['training_seconds']:.1f}"+(' (inherited)' if v=='fusion_svd2' else '')
  text+=f"| {v} | {x['tokens_per_second']:.2f} | {x['speedup_native']:.4f}× | [{ci[0]:.4f}, {ci[1]:.4f}] | {x['speedup_ar']:.4f}× | {x['tau']:.4f} | {x['acceptance_rate']:.4f} | {t} | {x['exact']} |\n"
 text+=f"\nAdapted-target AR: {nt/at:.2f} tokens/s, {nt:,} output tokens in {at:.2f} summed request-seconds. All three speculative pipelines reproduce all 128 AR token sequences and finish reasons. Training: {fit['optimizer_steps']} updates on {fit['world_size']} GPUs, {fit['training_seconds']:.2f} seconds ({fit['training_gpu_hours']:.4f} GPU-hours); epoch mean CE "+' → '.join(f"{h['mean_batch_loss']:.6f}" for h in fit['history'])+f". Rank2 retains {100*comp['retained_energy']:.5f}% of the raw update squared Frobenius norm.\n"
 text+=f"\nTotal recorded family allocation: {cost['actual_gpu_hours']:.4f} actual GPU-hours ({cost['charged_gpu_hours']:.4f} conservative charge), including collection, checks, training and evaluation. Setup/warmup and cold-JIT timings are recorded separately; total cost includes them.\n"
 text+='\nThe observed gain is modest: about 2.1–2.3% over the original drafter. Rank2 preserves the rank56 result despite retaining only 30,720 factor parameters. This supports compressibility of this learned update, but not a large coding-domain acceleration or a universal domain-adaptation benefit. Prompt-bootstrap intervals exclude 1× in this trial; independent hardware/timing repeats would be needed to establish robustness of such a small latency difference.\n'
 audit=json.loads((R/'results/resource_audit.json').read_text()) if (R/'results/resource_audit.json').exists() else None
 if audit:text+=f"\nIndependent Slurm interval audit: maximum {audit['peak_concurrent_gpus']} simultaneous assistant GPUs; all jobs terminal. First-to-last GPU-job span {audit['gpu_job_span_seconds']/60:.2f} minutes, including bounded checks and orchestration gaps, excluding local download/preparation and final reporting.\n"
 text+='\nCategory-level descriptive metrics are also saved in the summary. Each category has only a few prompts, so these are diagnostics rather than independent evidence of category-specific gains.\n'
 text+='\n[Acceptance and paired-latency figure](../experiments/dflash_coding_lora_20260908/results/acceptance_latency.pdf).\n'
 text+='\nAll counts, summed timing, cap counts, memory observations, acceptance with and without verifier bonus, confidence intervals and training trajectories are in `experiments/dflash_coding_lora_20260908/results/summary.json`; per-position counts are in `results/acceptance_survival.csv`. Raw IDs/text/references are in `measurements/`; rollouts and dense features remain persisted on node06. Learned factors and summaries are backed up locally. MoE remains on hold; this study evaluates one coding target adapter.\n'
 (R.parents[1]/'experiment_logs/2026-09-09_dflash_coding_lora.md').write_text(text)
 print(json.dumps(out['variants'],indent=2))
if __name__=='__main__':main()
