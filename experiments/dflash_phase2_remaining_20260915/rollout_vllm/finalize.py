"""Verify complete original cohort before exposing it to feature extraction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
pair=sys.argv[1];prompts=read(HERE/'prompts.json');prompts=prompts['rows'] if isinstance(prompts,dict) else prompts
prompts=prompts[:16384];assert len(prompts)==len({r['id'] for r in prompts})==16384
fp=fingerprint(pair);psha=sha(HERE/'prompts.json');files=[];response_tokens=0;reused=0
for expected in prompts:
 p=run(pair)/'rollouts'/(digest(expected['id'])+'.json');r=read(p)
 assert r['id']==expected['id'] and r['messages']==expected['messages']
 assert r['fingerprint']==fp and r['source_prompts_sha']==psha
 assert r['full_ids']==r['prompt_token_ids']+r['output_ids']
 assert r['prompt_length']==len(r['prompt_token_ids'])
 assert 0<len(r['output_ids'])<=4096
 if r.get('backend')=='vllm':
  assert r['response_cap']==4096 and r['finish_reason'] in ('stop','length')
  assert r['finish_reason']!='length' or len(r['output_ids'])==4096
 else:reused+=1
 files.append(str(p));response_tokens+=len(r['output_ids'])
put(run(pair)/'rollouts/manifest.json',dict(complete=True,files=files,prompts_sha=psha,fingerprint=fp,response_tokens=response_tokens,reused_records=reused))
print(pair,'complete',len(files),'response tokens',response_tokens,'reused',reused)
