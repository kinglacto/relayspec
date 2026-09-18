"""Report only complete 128-prompt cohorts, with explicit output agreement."""
import csv,hashlib,json,math,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 manifest=read(R/'manifest.json');fits={f['id']:f for f in manifest['fits']}
 parent_source=ROOT/'experiments/dflash_mse100_20260914/results/recipe_comparison.json'
 parents={p['fit']:p for p in read(parent_source) if p['recipe'].startswith('MSE ')}
 refs={}
 for method in ['native','ar']:
  for task in manifest['eval_tasks']:
   p=ROOT/'experiments/dflash_phase2_20260913/measurements'/f'T1_{method}_{task}_part0.json';x=read(p)
   assert x['complete'] and len(x['rows'])==128
   rows={r['id']:r for r in x['rows']};assert len(rows)==128
   refs[method,task]=(rows,sha(p))
 rows=[];events=[];partial=[]
 for p in sorted((R/'measurements').glob('*.json')):
  x=read(p)
  if not x['complete'] or len(x['rows'])!=128:
   partial.append({'cell':x['cell'],'epoch':x['auf_epoch'],'task':x['task'],'prompts':len(x['rows'])});continue
  f=fits[x['cell']];epoch=x['auf_epoch'];s=read(R/'runs'/x['cell']/f'epoch{epoch}'/'summary.json')
  assert not s['preflight_only'] and s['complete'] and s['auf_epoch']==epoch
  assert x['export_sha256']==s['export_sha256']
  assert s['mse_parent']['parent_epoch']==3 and s['selection']['examples_per_epoch']==f['auf_examples']
  assert s['selection']['overlap_unique']==0 if f['scope']=='unseen' else s['selection']['overlap_unique']>0
  native,nhash=refs['native',x['task']];ar,ahash=refs['ar',x['task']]
  out={r['id']:r for r in x['rows']};assert len(out)==128 and set(out)==set(native)==set(ar)
  for record in list(out.values())+list(native.values()):
   assert sum(record['emitted_lengths'])==len(record['output_ids'])-1, 'Emitted lengths must account for every token after the initial target-prefill token'
  native_agreement=sum(out[k]['output_ids']==native[k]['output_ids'] for k in out)
  ar_agreement=sum(out[k]['output_ids']==ar[k]['output_ids'] for k in out)
  for key in out:
   for method,ref in [('native',native),('ar',ar)]:
    a=ref[key]['output_ids'];b=out[key]['output_ids']
    if a==b:continue
    j=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
    events.append(dict(cell=x['cell'],epoch=epoch,task=x['task'],id=key,reference=method,first_mismatch=j,reference_token=a[j] if j<len(a) else None,output_token=b[j] if j<len(b) else None))
  parent=parents[f['parent']]['tasks'][x['task']]
  assert abs(parents[f['parent']]['fit_seconds']-s['mse_parent']['parent_fit_seconds'])<1e-4
  tps=statistics.mean(v['mean_tps'] for v in out.values());native_tps=statistics.mean(v['mean_tps'] for v in native.values());lengths=[n for v in out.values() for n in v['emitted_lengths']]
  assert lengths and all(1<=n<=16 for n in lengths)
  rows.append(dict(cell=x['cell'],mse_coverage=f['mse_coverage'],mse_examples=f['mse_examples'],auf_scope=f['scope'],auf_examples=f['auf_examples'],auf_unique_examples=s['selection']['unique_examples'],auf_overlap_unique=s['selection']['overlap_unique'],auf_overlap_percent=100*s['selection']['overlap_unique']/s['selection']['unique_examples'],auf_epoch=epoch,task=x['task'],prompts=128,mean_request_tps=tps,vs_native=tps/native_tps,parent_vs_native=parent['speedup'],vs_mse_parent=(tps/native_tps)/parent['speedup'],parent_acceptance=parent['acceptance'],acceptance_change_from_parent=statistics.mean(lengths)-parent['acceptance'],parent_comparison_sha256=sha(parent_source),vs_native_percent=100*(tps/native_tps-1),average_acceptance=statistics.mean(lengths),verification_steps=len(lengths),mean_ttft_ms=1000*statistics.mean(v['ttft'] for v in out.values()),evaluation_seconds=sum(v['seconds'] for v in out.values()),mean_request_seconds=statistics.mean(v['seconds'] for v in out.values()),latency_reduction_percent=100*(1-sum(v['seconds'] for v in out.values())/sum(v['seconds'] for v in native.values())),peak_gpu_bytes=max(v['peak_gpu_bytes'] for v in out.values()),output_tokens=sum(len(v['output_ids']) for v in out.values()),exact_native=native_agreement,exact_ar=ar_agreement,mse_fit_minutes=s['mse_parent']['parent_fit_seconds']/60,auf_fit_minutes=s['training_seconds']/60,cumulative_fit_gpu_hours=s['cumulative_mse_auf_gpu_hours'],measurement_sha256=sha(p),export_sha256=x['export_sha256'],native_reference_sha256=nhash,ar_reference_sha256=ahash,valid_matched_native_comparison=native_agreement==128))
 quarantined=[r for r in rows if not r['valid_matched_native_comparison']]
 rows=[r for r in rows if r['valid_matched_native_comparison']]
 rows.sort(key=lambda r:(r['task'],-r['vs_native']))
 dest=R/'results';dest.mkdir(exist_ok=True)
 result={'complete_cohorts':len(rows),'expected_cohorts':len(fits)*12,'rows':rows,'quarantined':quarantined,'partial':partial,'disagreements':events,'pending_scope_definitions':[f['id'] for f in fits.values() if f['selection_status']!='defined']}
 (dest/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 if rows:
  with (dest/'results.csv').open('w',newline='') as h:
   w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# T1 MSE → AUF epoch comparison','',f"**{len(rows)}/{len(fits)*12} complete evaluation cohorts.** Incomplete cohorts are excluded from performance comparisons. The seen arm uses the first 4k/8k unique records. Its 4k-parent/8k-AUF cells have 50% overlap; other seen cells have 100% overlap. Unseen cells have zero overlap. No repeated records.",'','Start from MSE epoch 3; continue one three-epoch AUF trajectory and evaluate epochs 1, 2 and 3. All use the same four 128-prompt workloads, greedy nonthinking Transformers decoding and a 2,048-token response cap. Each workload is reported separately. AUF epoch 1 here uses the first third of a three-epoch schedule; it is not an independently scheduled one-epoch fit.','',"Speedup is the ratio of arithmetic mean per-request TPS to the existing matched native control; acceptance is pooled emitted tokens per verification step, including the correction/bonus token and the actual EOS/cap truncation. The initial target-prefill token is outside these steps; the report checks that summed step lengths equal output tokens minus that initial token for every request. Latency reduction is 1 − (total request seconds / native total request seconds); it is distinct from the mean-TPS ratio. MSE fit time is the parent cost, AUF fit time is cumulative through the displayed checkpoint. Fitting GPU-hours include both stages but exclude feature extraction, model setup, evaluation and allocation idle time. Existing MSE parents are reused; their cost is included for recipe comparison, not charged again as new work. All performance rows are sorted by descending speedup within workload. Native output agreement is checked on all 128 prompts; AR disagreement is reported, not automatically waived by short validation traces.",'','| Workload | MSE coverage / examples | AUF data / examples | AUF epoch | vs native | MSE parent vs native | vs MSE parent | TPS change | Latency reduction | Avg acceptance | TPS | Native exact | AR exact | MSE min | AUF min | MSE + AUF fit GPU-h |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for z in rows:
  lines.append(f"| {z['task']} | {z['mse_coverage']}% / {z['mse_examples']} | {z['auf_scope']} ({z['auf_overlap_percent']:.0f}% overlap) / {z['auf_examples']} | {z['auf_epoch']} | {z['vs_native']:.4f}× | {z['parent_vs_native']:.4f}× | {z['vs_mse_parent']:.4f}× | {z['vs_native_percent']:+.2f}% | {z['latency_reduction_percent']:+.2f}% | {z['average_acceptance']:.4f} | {z['mean_request_tps']:.2f} | {z['exact_native']}/128 | {z['exact_ar']}/128 | {z['mse_fit_minutes']:.2f} | {z['auf_fit_minutes']:.2f} | {z['cumulative_fit_gpu_hours']:.3f} |")
 if quarantined:lines += ['',f'**{len(quarantined)} cohorts quarantined for native-output disagreements.** Their performance numbers are excluded pending investigation; raw outputs and mismatch locations are preserved in results.json.']
 (dest/'table.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'complete_cohorts':len(rows),'partial_cohorts':len(partial),'native_disagreements':sum(e['reference']=='native' for e in events)}))
if __name__=='__main__':main()
