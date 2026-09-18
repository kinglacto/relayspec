"""Compare saved upstream AR/native token IDs without modifying generation."""
import json
from pathlib import Path
r=Path(__file__).resolve().parent
raw=json.loads((r/'raw.json').read_text())
assert raw['complete']
a={x['group_id']:x for x in raw['methods']['ar']}
n={x['group_id']:x for x in raw['methods']['native']}
assert a.keys()==n.keys() and len(a)==2
rows=[]
for gid,x in a.items():
 y=n[gid];xx=x['output_ids'];yy=y['output_ids']
 first=next((i for i,(u,v) in enumerate(zip(xx,yy)) if u!=v),None)
 if first is None and len(xx)!=len(yy):first=min(len(xx),len(yy))
 rows.append(dict(group_id=gid,exact_tokens=xx==yy,exact_finish=x['finish_reason']==y['finish_reason'],ar_tokens=len(xx),native_tokens=len(yy),ar_seconds=x['seconds'],native_seconds=y['seconds'],first_difference_zero_based=first,ar_token_at_difference=xx[first] if first is not None and first<len(xx) else None,native_token_at_difference=yy[first] if first is not None and first<len(yy) else None,ar_text=x['text'],native_text=y['text'],native_acceptance_lengths=y['acceptance_lengths']))
summary=dict(prompts=len(rows),exact_tokens=sum(x['exact_tokens'] for x in rows),exact_tokens_and_finish=sum(x['exact_tokens'] and x['exact_finish'] for x in rows),cap=raw['cap'],rows=rows)
(r/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
