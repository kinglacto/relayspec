"""Report only completed128-request cells; never select a recipe from missing rows."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent;P=R.parent
fits=json.loads((R/'manifest.json').read_text())['fits'];data=json.loads((P/'results/standalone_all.json').read_text());lookup={(r.get('cell'),r['task']):r for r in data if r['pair']=='T1' and r['prompts']==128}
lines=['# T1 five-W training-size / anchor sweep','', 'Three epochs; unchanged128 prompts per workload: MATH, GSM8K, code and chat. Throughput is the mean of per-request token rates. AUF/decaying CE use block anchors; MSE uses paired token positions. LR: AUF/decaying CE1e-4, MSE1e-3. Missing measurements are pending, not zero. Training time excludes reusable feature extraction and includes all three epochs.','', '| Loss | Examples | Anchors | Training min | MATH TPS | MATH vs native | GSM TPS | GSM vs native | Code TPS | Code vs native | Chat TPS | Chat vs native |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'];rows=[]
for f in fits:
 values={t:lookup.get((f['id'],t)) for t in ['math','gsm','code','chat']};summary=P/'runs'/f['id']/'summary.json';fit=json.loads(summary.read_text()) if summary.exists() else {};seconds=fit.get('training_seconds') if fit.get('complete') else None;v=[f['loss'],str(f['examples']),str(f['anchors']),f"{seconds/60:.2f}" if seconds is not None else 'pending']
 for t in ['math','gsm','code','chat']:
  z=values[t];v += [f"{z['mean_tps']:.2f}",f"{100*(z['speedup_vs_native']-1):+.2f}%"] if z else ['pending','pending']
 lines.append('| '+' | '.join(v)+' |');rows.append({'cell':f,'results':{t:({k:x for k,x in z.items() if k!='request_tps'} if z else None) for t,z in values.items()}})
lines+=['', '## Average emitted tokens per verification', '', 'Includes the correction/bonus token. Values are from completed 128-prompt evaluations only, using the same pooled counter aggregation as the standalone report.', '', '| Loss | Examples | MATH | GSM8K | Code | Chat |', '|---|---:|---:|---:|---:|---:|']
for row in rows:
 f=row['cell'];v=[f['loss'],str(f['examples'])]
 for task in ['math','gsm','code','chat']:
  z=row['results'][task];a=z.get('emitted_per_verification') if z else None;v.append(f'{a:.3f}' if a is not None else 'pending')
 lines.append('| '+' | '.join(v)+' |')
lines+=['','Selection remains pending until the sweep finishes. One common example/anchor/three-epoch recipe will then be used for P1, retaining MSE, AUF and decaying CE. Existing restarted1+2-epoch AUF trials are excluded from this fresh-schedule table.']
(P/'results/t1_sweep.md').write_text('\n'.join(lines)+'\n');(P/'results/t1_sweep.json').write_text(json.dumps(rows,indent=2)+'\n')
print(sum(v is not None for r in rows for v in r['results'].values()),'of'+str(sum(len(f['tasks']) for f in fits))+' task cells complete')
