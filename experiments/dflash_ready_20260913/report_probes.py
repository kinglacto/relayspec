"""Merge disjoint probe shards and report paired latency-retention uncertainty."""
from pathlib import Path
import json,re,statistics,csv
import numpy as np
R=Path(__file__).resolve().parent;groups={};out=[]
for p in sorted((R/'measurements').glob('*_full_*_part*.json')):
 x=json.loads(p.read_text())
 if x.get('phase')!='full' or 'probe' not in x.get('methods',{}):continue
 suite=re.sub(r'_part\d+$','',p.stem.split('_full_',1)[1]);key=(x['domain'],suite)
 g=groups.setdefault(key,dict(rows={},files=[],workers=set(),expected_workers=x['workers'],complete=True,contract=x))
 for k in ['target_adapter','dtype','cap','temperature','top_p','top_k','attention_backend']:
  assert g['contract'][k]==x[k],(key,k)
 assert x['workers']==g['expected_workers'];assert x['worker'] not in g['workers'];g['workers'].add(x['worker']);g['complete'] &= x['complete'];g['files'].append(str(p.relative_to(R)))
 for row in x['methods']['probe']:
  assert row['group_id'] not in g['rows'],(key,row['group_id']);g['rows'][row['group_id']]=row
for (d,suite),g in groups.items():
 if not g['complete'] or len(g['workers'])!=g['expected_workers'] or len(g['rows'])!=128:continue
 rows=list(g['rows'].values());steps=[v for r in rows for v in r.get('acceptance_lengths',[])]
 result=dict(domain=d,intervention=suite,prompts=len(rows),mean_rollout_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows),total_seconds=sum(r['seconds'] for r in rows),acceptance=statistics.mean(steps) if steps else None,source_files=g['files'])
 repeat=re.match(re.escape(d)+r'_repeat(\d+)_',suite)
 prefix=f'{d}_repeat{repeat.group(1)}_' if repeat else ''
 native=groups.get((d,prefix+d+'_1_native'));full=groups.get((d,prefix+d+'_0_full'))
 if native and full and set(g['rows'])==set(native['rows'])==set(full['rows']):
  ids=sorted(g['rows']);t=np.array([g['rows'][i]['seconds'] for i in ids]);t0=np.array([native['rows'][i]['seconds'] for i in ids]);tf=np.array([full['rows'][i]['seconds'] for i in ids]);den=(t0-tf).sum();base=statistics.mean(len(r['output_ids'])/r['seconds'] for r in native['rows'].values());result['gain_pct_vs_native']=100*(result['mean_rollout_tps']/base-1)
  result['retained_latency_reduction']=(t0-t).sum()/den if den>0 else None
  rng=np.random.default_rng(42);ind=rng.integers(0,len(ids),(2000,len(ids)));bden=(t0-tf)[ind].sum(1);valid=bden>0
  ratios=(t0-t)[ind].sum(1)[valid]/bden[valid];result['retention_ci95']=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None
  result['bootstrap_positive_denominator_fraction']=float(valid.mean())
 out.append(result)
(R/'results/probes.json').write_text(json.dumps(out,indent=2))
lines=['# Five-W AUF mechanistic interventions','', 'Available results; remaining KiCad interventions were cancelled by the user. Transformers, active target LoRA,128 prompts/domain. Native-relative gain uses mean per-rollout TPS. Retention uses summed request latency reduction;95% intervals resample paired prompts (2,000 draws). Matched repeat rounds are included where available; prompt-bootstrap intervals do not capture between-run variance. Static variants use the same dense fusion kernel; this is not low-rank kernel acceleration.','', '| Domain | Intervention | Mean TPS | Gain vs native | Acceptance | Retained latency reduction (95% CI) |','|---|---|---:|---:|---:|---:|']
for x in sorted(out,key=lambda x:(x['domain'],x['intervention'])):
 gain=x.get('gain_pct_vs_native');ret=x.get('retained_latency_reduction');ci=x.get('retention_ci95');a=x['acceptance'];lines.append(f"| {x['domain']} | {x['intervention']} | {x['mean_rollout_tps']:.2f} | {gain:+.2f}% | {a:.2f} | {ret:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |" if gain is not None and ret is not None and ci and a else f"| {x['domain']} | {x['intervention']} | {x['mean_rollout_tps']:.2f} | Pending controls | {a} | Pending controls |")
(R/'results/probes.md').write_text('\n'.join(lines)+'\n');print(len(out),'complete probe interventions')
