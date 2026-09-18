"""Join only complete per-request measurements; preserve missing controls as null."""
import statistics
import numpy as np
from common import *
def summarize(files):
 groups={}
 for file in files:
  x=read(file)
  if not x.get('complete') or x.get('preflight'):continue
  key=(x['pair'],x.get('cell'),x['method'],x.get('probe'),x['task']);entry=groups.setdefault(key,[]);entry.extend(x['rows'])
 result=[]
 for (pair,cell,method,probe,task),rows in groups.items():
  ids=[r['id'] for r in rows]
  if len(rows)!=128 or len(set(ids))!=128:continue
  emitted=[v for r in rows for v in r['emitted_lengths']]
  training=read(R/'runs'/cell/'summary.json') if cell and (R/'runs'/cell/'summary.json').exists() else None
  result.append({'pair':pair,'cell':cell,'method':method,'probe':probe,'task':task,'prompts':128,'mean_tps':statistics.mean(r['mean_tps'] for r in rows),'mean_seconds':statistics.mean(r['seconds'] for r in rows),'emitted_per_verification':statistics.mean(emitted) if emitted else None,'trainable_parameters':training['trainable_parameters'] if training else None,'fit_seconds':training['training_seconds'] if training else None,'fit_gpu_hours':training['training_gpu_hours'] if training else 0,'recipe':training['cell']['recipe'] if training else None,'request_tps':{x['id']:x['mean_tps'] for x in rows}})
 for r in result:
  for control in ['ar','native']:
   ref=next((v for v in result if v['pair']==r['pair'] and v['task']==r['task'] and v['method']==control and not v['cell'] and not v['probe']),None)
   r['speedup_vs_'+control]=r['mean_tps']/ref['mean_tps'] if ref else None
   if ref:
    ids=sorted(r['request_tps']);assert set(ids)==set(ref['request_tps'])
    v=np.array([r['request_tps'][i] for i in ids]);base=np.array([ref['request_tps'][i] for i in ids]);samples=np.random.default_rng(42).integers(0,len(ids),size=(2000,len(ids)))
    ratio=v[samples].mean(1)/base[samples].mean(1);r['speedup_ci95_vs_'+control]=np.quantile(ratio,[.025,.975]).tolist()
  if r['probe']:
   full=next((v for v in result if v['cell']==r['cell'] and v['task']==r['task'] and not v['probe']),None)
   native=next((v for v in result if v['pair']==r['pair'] and v['task']==r['task'] and v['method']=='native' and not v['cell']),None)
   r['latency_reduction_retained']=(native['mean_seconds']-r['mean_seconds'])/(native['mean_seconds']-full['mean_seconds']) if full and native and native['mean_seconds']>full['mean_seconds'] else None
 return result
def main():
 rows=summarize(sorted((R/'measurements').glob('*.json')));put(R/'results/table.json',rows)
 text='# Phase 2 results\n\nOnly completed128-prompt results are included. Missing baselines are not zeros. Fit time excludes capture and evaluation. Acceptance is emitted tokens per verification; raw accepted-proposal counts are not supplied by the current upstream stats API.\n\n'
 text+='| Pair/task | Cell | Gain vs native (%) | × AR | Mean TPS | Emitted/verify | Parameters | Fit min | Fit GPU h |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
 def fmt(x):return '—' if x is None else f'{x:.3f}'
 for r in rows:
  gain=100*(r['speedup_vs_native']-1) if r['speedup_vs_native'] else None
  text+=f"| {r['pair']}/{r['task']} | {r['cell'] or r['method']} {r['probe'] or ''} | {fmt(gain)} | {fmt(r['speedup_vs_ar'])} | {fmt(r['mean_tps'])} | {fmt(r['emitted_per_verification'])} | {r['trainable_parameters'] or '—'} | {fmt(r['fit_seconds']/60 if r['fit_seconds'] is not None else None)} | {fmt(r['fit_gpu_hours'])} |\n"
 (R/'results/table.md').write_text(text)
 if rows:
  methods='\n## Training and execution\n\nRectangular five-W, direct fusion, BA replacement and joint interfaces retain a frozen source draft body. Body128 is native-body-only adaptation with frozen fusion. All fit recipes and per-request confidence intervals are saved in the linked JSON table. MSE is normalized per-layer plus post-RMSNorm context reconstruction; AUF and gamma7 decay use the pinned objectives described in phase2.md. Models/features are pinned by each pair contract. Single-request evaluations use Transformers BF16 SDPA, greedy/non-thinking and the actual target verifier,128 prompts per task at cap2048.\n\n'
  for pair in sorted({r['pair'] for r in rows}):
   c=read(R/'configs'/f'{pair}.json');methods+=f'### {pair}\n\nSource `{c["source_model_id"]}` → target `{c["target_model_id"]}`; source revision `{c["source_revision"]}`, target revision `{c["target_revision"]}`. Target layers `{c["target_layers"]}`; contract SHA256 `{revision(c)}`.\n\n'
  methods+='Full formulae and implementation: [Phase 2](../phase2.md), [code](../experiments/dflash_phase2_20260913/README.md), [metrics](../experiments/dflash_phase2_20260913/results/table.json). Preparation time is recorded separately in cache summaries and must be included in total adaptation cost; fit time alone is not end-to-end cost.\n'
  (ROOT/'experiment_logs/2026-09-13_dflash_phase2.md').write_text(text+methods)
 print(f'{len(rows)} complete rows')
if __name__=='__main__':main()
