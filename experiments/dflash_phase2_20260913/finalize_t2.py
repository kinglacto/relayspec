"""Assemble completed disjoint Qwen4B shards in original T1 prompt order."""
from pathlib import Path
import json,hashlib,fcntl
shared=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit');out=shared/'T2_generated'
with (out/'merge.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not all((out/f'complete{i}.json').exists() for i in range(8)):raise SystemExit(0)
 rows={}
 for i in range(8):
  for line in (out/f'part{i}.jsonl').read_text().splitlines():
   x=json.loads(line);assert x['id'] not in rows;rows[x['id']]=x
 original=json.loads((shared/'T1/cohort.json').read_text())['rows'][:4096];assert set(rows)=={x['id'] for x in original}
 result=[]
 for r in original:
  x=rows[r['id']];ids=x['prompt_token_ids']+x['output_ids'];dest=shared/'T2/tokens'/f"{x['id']}.json";dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps({'full_ids':ids,'prompt_length':len(x['prompt_token_ids'])})+'\n')
  result.append({'id':x['id'],'token_hash':hashlib.sha256(json.dumps(ids,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'tokens_file':str(dest),'source_row_id':x['source_row_id'],'length':len(ids),'response_length':len(x['output_ids'])})
 dest=shared/'T2/cohort.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps({'target_revision':'1cfa9a7208912126459214e8b04321603b3df60c','rows':result,'generation_backend':'vllm','generation_source':str(out),'response_cap':4096,'unique_examples':4096,'thinking':False,'temperature':0}));tmp.replace(dest)
 (out/'complete.json').write_text(json.dumps({'complete':True,'rows':len(result),'cohort':str(dest)}))
 print('T2 cohort assembled:4096',flush=True)
