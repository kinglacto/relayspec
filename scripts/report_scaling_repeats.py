"""Paired repeated timing of frozen frontier candidates, with no refitting."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parents[1];family=root/'experiments/dflash_scaling_decay_20260913'
fits=json.loads((family/'results/paired_analysis.json').read_text())['rows'];out=[]
for p in sorted((root/'experiments/dflash_transformers_20260912/measurements').glob('*_full_frontier_repeat*_part0.json')):
 x=json.loads(p.read_text())
 if not x['complete']:continue
 native={r['group_id']:r for r in x['methods']['native']};assert len(native)==128
 for method,rows in x['methods'].items():
  assert {r['group_id'] for r in rows}==set(native)
  a=np.array([len(r['output_ids'])/r['seconds'] for r in rows]);b=np.array([len(native[r['group_id']]['output_ids'])/native[r['group_id']]['seconds'] for r in rows])
  rng=np.random.default_rng(42);ids=rng.integers(0,128,(2000,128));ci=np.quantile(100*(a[ids].mean(1)/b[ids].mean(1)-1),[.025,.975])
  fit=next((f['training_seconds'] for f in fits if f['domain']==x['domain'] and f['source_method']==method),None)
  assert method=='native' or fit is not None,(method,'missing provenance')
  out.append(dict(domain=x['domain'],method=method,repeat=int(p.name.split('frontier_repeat')[1].split('_')[0]),mean_tps=float(a.mean()),gain_pct=float(100*(a.mean()/b.mean()-1)),ci95=ci.tolist(),training_seconds=fit or 0,source=str(p.relative_to(root))))
(family/'results/frontier_repeats.json').write_text(json.dumps(out,indent=2))
s='## Repeated frontier timings\n\nSame frozen checkpoints and128 prompts, native in each allocation; method order reverses in round1. No training repeated. Intervals are2,000 paired prompt bootstrap resamples (seed42), conditional on each timing round; they do not measure variation across machines or training seeds. Close rankings should not be interpreted as a reliable winner from one run.\n\n| Domain | Method | Round | Mean TPS | Gain vs native | 95% paired interval | Original fit min |\n|---|---|---:|---:|---:|---|---:|\n'
for x in out:s+=f"| {x['domain']} | {x['method']} | {x['repeat']} | {x['mean_tps']:.2f} | {x['gain_pct']:.2f}% | [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]% | {x['training_seconds']/60:.2f} |\n"
(family/'results/frontier_repeats.md').write_text(s)
for p in [root/'scaling.md',root/'experiment_logs/2026-09-13_dflash_matched_scaling.md']:
 text=p.read_text().split('\n## Repeated frontier timings')[0];p.write_text(text+'\n'+s)
print(len(out),'completed repeat rows')
