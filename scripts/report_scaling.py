"""Consolidate matched AUF/decay scaling, preserving missing cells explicitly."""
from pathlib import Path
import json,datetime
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for loss,family in [('AUF','dflash_scaling_transformers_20260912'),('Decaying CE','dflash_scaling_decay_20260913')]:
 for x in json.loads((ROOT/'experiments'/family/'results/table.json').read_text()):
  x=dict(x,loss=loss);x['architecture']={'maps':'Five W','body':'Body r128','maps_full':'Five W','body_r128':'Body r128'}[x['architecture']];x['acceptance']=x.get('acceptance',x.get('acceptance_length'));rows.append(x)
keys={(x['domain'],x['loss'],x['architecture'],x['examples'],x['anchors']):x for x in rows};assert len(keys)==len(rows)
grid=[(4096,a) for a in [8,24,32,64,128]]+[(n,32) for n in [8192,12288,16384]]
base={(x['domain'],x['method']):x for x in json.loads((ROOT/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text())}
s=f'''# Training-data and anchor scaling

Updated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M UTC}. **{len(rows)}/96 cells complete.** Missing cells remain Required; completed entries are full128-prompt evaluations.

Two architectures (five full W and body LoRA r128), two losses (AUF and upstream gamma7 positional decaying CE), three active target LoRAs. At4096 examples sweep anchors8/24/32/64/128; at32 anchors sweep examples4096/8192/12288/16384. This is two intersecting one-dimensional sweeps, not a full factorial scaling law. All cells use one epoch, global batch8, seed42, AdamW learning rate1e-4 and a4096-token training-response cap;512/1024/1536/2048 optimizer updates by example budget. Fits start independently; they are not continued checkpoints. The4096×32 cells reuse the matching original ablation fits and Transformer evaluations.

Examples denote presentations when the cached unique pool is smaller: GSM8K exhausts its compatible4096-question cache before repetition; KiCad exhausts its15366 unique cached examples before repetition at16384; NanoCoder has enough unique cached examples. Requested anchors are sampled blocks, not dense supervision of every position. Short responses can have fewer eligible blocks. Frozen-target feature caches are reused; fit time excludes their earlier generation/extraction costs. See the source experiment manifests and training summaries for realized supervision and provenance.

Evaluation uses Transformers on L40S, one request at a time, the same128 held-out prompts/domain, active target LoRA, greedy/nonthinking BF16, and generation caps2048/8192/2048 for GSM8K/KiCad/NanoCoder. Mean TPS is the arithmetic mean of per-rollout generated tokens divided by seconds. Native-relative gain is100×(mean TPS / native mean TPS−1); AR multiplier uses the same-domain AR mean. Acceptance is the recorded mean tokens per verification step, including bonus tokens. Output-agreement/length-validity checks were waived; no exact-equivalence claim follows from these timings. Results are exploratory, with repeated inspection of the same held-out cohort.

Fit time and GPU-hours are shown **per domain and per cell**, never pooled across adapters. Pareto membership is descriptive until close candidates receive repeated timing measurements. A faster mean alone is not evidence of a statistically distinct frontier.
'''
for d,title in [('math','GSM8K'),('kicad','KiCad'),('nanocoder','NanoCoder')]:
 s+=f"\n## {title}\n\nAR: {base[d,'ar']['tokens_per_second']:.2f} TPS; native DFlash: {base[d,'native']['tokens_per_second']:.2f} TPS.\n"
 for loss in ['AUF','Decaying CE']:
  s+=f'\n### {loss}\n\n| Architecture | Examples | Anchors | Gain vs native | × AR | Mean TPS | Acceptance | Params | Fit min | GPU-hours | Status |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n'
  for arch in ['Five W','Body r128']:
   for n,a in grid:
    x=keys.get((d,loss,arch,n,a))
    if x is None:s+=f'| {arch} | {n} | {a} | — | — | — | — | — | — | — | Required |\n';continue
    s+=f"| {arch} | {n} | {a} | {x['speedup_pct_vs_native']:+.2f}% | {x['mean_rollout_tps']/base[d,'ar']['tokens_per_second']:.3f}× | {x['mean_rollout_tps']:.2f} | {x['acceptance']:.3f} | {x['parameters']:,} | {x['training_seconds']/60:.2f} | {x['training_gpu_hours']:.4f} | {'Reused' if x['reused'] else 'Complete'} |\n"
s+='\n## Artifacts\n\nAUF source: `experiments/dflash_scaling_transformers_20260912/results/table.json`; CE source: `experiments/dflash_scaling_decay_20260913/results/table.json`. Raw per-request outputs and individual fit summaries are retained within each family.\n\nAUF plots: [fit wall time](experiments/dflash_scaling_transformers_20260912/results/pareto_training_seconds.pdf), [fit GPU-hours](experiments/dflash_scaling_transformers_20260912/results/pareto_training_gpu_hours.pdf). Combined-loss plots: [fit wall time](experiments/dflash_scaling_decay_20260913/results/combined_training_seconds.pdf), [fit GPU-hours](experiments/dflash_scaling_decay_20260913/results/combined_training_gpu_hours.pdf). All96 cells are included. Paired-prompt intervals and evaluation costs: `experiments/dflash_scaling_decay_20260913/results/paired_analysis.json`. Latency/cost views: [wall time](experiments/dflash_scaling_decay_20260913/results/latency_training_seconds.pdf), [GPU-hours](experiments/dflash_scaling_decay_20260913/results/latency_training_gpu_hours.pdf). Marginal preparation reused existing caches; historical cold-start construction cost is excluded. Repeated timing confirmation remains separate.\n'
(ROOT/'scaling.md').write_text(s);print(f'Wrote scaling.md: {len(rows)}/96 complete')
