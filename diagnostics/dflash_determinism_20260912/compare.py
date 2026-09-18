from pathlib import Path
import json
R=Path(__file__).resolve().parent
results=[]
for folder in sorted((R/'measurements').glob('*')):
 paths=[folder/(s+'.json') for s in ['ar','native']]
 if not all(p.exists() for p in paths):continue
 a,b=[json.loads(p.read_text()) for p in paths]
 ar={x['group_id']:x for x in a['rows']};nr={x['group_id']:x for x in b['rows']}
 bad=[];ids=sorted(set(ar)&set(nr))
 for key in ids:
  x,y=ar[key],nr[key];u,v=x['output_ids'],y['output_ids']
  if (u,x['finish_reason'])!=(v,y['finish_reason']):
   i=next((i for i,(p,q) in enumerate(zip(u,v)) if p!=q),min(len(u),len(v)))
   bad.append(dict(group_id=key,first_difference=i,ar_token_ids=u[max(0,i-4):i+5],native_token_ids=v[max(0,i-4):i+5],ar_length=len(u),native_length=len(v),ar_finish=x['finish_reason'],native_finish=y['finish_reason']))
 row=dict(profile=folder.name,complete=a.get('complete') and b.get('complete'),checked=len(ids),exact=len(ids)-len(bad),ar_tps=a.get('tokens_per_second'),native_tps=b.get('tokens_per_second'),disagreements=bad)
 results.append(row)
(R/'comparison.json').write_text(json.dumps(results,indent=2))
for row in results:
 print(row['profile'],row['exact'],'/',row['checked'])
 for x in row['disagreements']:print(x)
