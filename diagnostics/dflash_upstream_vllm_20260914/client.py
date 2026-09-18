import json,time,sys,requests
from pathlib import Path
r=Path(__file__).resolve().parent;side=sys.argv[1];url='http://127.0.0.1:19314'
for _ in range(300):
 try:
  if requests.get(url+'/health',timeout=2).status_code==200:break
 except requests.RequestException:pass
 time.sleep(2)
else:raise RuntimeError('Server not ready')
rows=[]
for i,p in enumerate(json.loads((r/'prompts.json').read_text())):
 body=dict(model='diagnostic-target',messages=[dict(role='user',content=p['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.')],max_tokens=2048,temperature=0,top_p=1,seed=0,chat_template_kwargs={'enable_thinking':False},return_token_ids=True)
 t=time.perf_counter();response=requests.post(url+'/v1/chat/completions',json=body,timeout=240);response.raise_for_status();value=response.json();assert value['choices'][0].get('token_ids') is not None,value
 rows.append(dict(index=i,question=p['question'],reference=p['answer'],seconds=time.perf_counter()-t,response=value,request=body));(r/f'{side}.json').write_text(json.dumps(rows,indent=2));print(side,i+1,flush=True)
if side=='native':
 ar=json.loads((r/'ar.json').read_text());checks=[]
 for a,n in zip(ar,rows):
  x=a['response']['choices'][0];y=n['response']['choices'][0];xx=x['token_ids'];yy=y['token_ids'];first=next((i for i,(v,w) in enumerate(zip(xx,yy)) if v!=w),min(len(xx),len(yy)) if len(xx)!=len(yy) else None)
  checks.append(dict(index=a['index'],exact_tokens=xx==yy,exact_finish=x['finish_reason']==y['finish_reason'],ar_tokens=len(xx),native_tokens=len(yy),first_difference_zero_based=first,ar_text=x['message']['content'],native_text=y['message']['content']))
 (r/'comparison.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
