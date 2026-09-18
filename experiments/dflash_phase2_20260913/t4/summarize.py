"""Summarize completed full T4 measurements; missing rows remain explicit."""
from pathlib import Path
import json,csv,statistics
r=Path(__file__).resolve().parent
methods=['ar','native','unfitted','mse','auf','decay','body_auf','body_decay']
data={}
for m in methods:
 p=r/'measurements'/f'{m}.json'
 if p.exists():data[m]=json.loads(p.read_text())
rows=[]
for task in ['math','gsm','code','chat']:
 def rate(m):
  v=[x for x in data.get(m,[]) if x['task']==task]
  return statistics.mean(x['mapped_tps'] for x in v) if len(v)==128 else None
 ar,native=rate('ar'),rate('native')
 for m in methods:
  v=[x for x in data.get(m,[]) if x['task']==task];tps=rate(m)
  row={'task':task,'method':m,'completed_prompts':len(v),'required_prompts':128,'mean_rollout_tps':tps,'speedup_vs_ar':tps/ar if tps and ar else None,'speedup_percent_vs_native':100*(tps/native-1) if tps and native else None}
  lengths=[y for x in v for y in x['acceptance']]
  row['mean_acceptance_length']=statistics.mean(lengths) if lengths else None
  row['fit_seconds']=0 if m in ['ar','native','unfitted'] else None
  fit=r/('body_fits' if m.startswith('body_') else 'fits')/m.removeprefix('body_')/'summary.json'
  if fit.exists():row['fit_seconds']=json.loads(fit.read_text())['seconds']
  rows.append(row)
out=r/'measurements';out.mkdir(exist_ok=True)
(out/'table.json').write_text(json.dumps(rows,indent=2)+'\n')
with (out/'table.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows,indent=2))
