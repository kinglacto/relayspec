"""Reuse exact saved Llama trajectories; pin T3's historical template date."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
from transformers import AutoTokenizer
prompts={r['id']:r for r in read(HERE/'prompts.json')['rows']}
for pair in ['T3','T4']:
 c=config(pair);tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True);d=read(run(pair)/'shared_candidates.json');kwargs={'date_string':'11 Sep 2026'} if pair=='T3' else {}
 assert all(m['generation']['revision']==c['target_revision'] and m['generation'].get('target_adapters') is None for m in d['provenance'])
 if pair=='T4':assert all(m['generation']['output_cap']==4096 for m in d['provenance'])
 fp=fingerprint(pair);psha=sha(HERE/'prompts.json');source_sha=sha(run(pair)/'shared_candidates.json');prepared=[]
 for r in d['rows']:
  src=prompts[r['id']];ids=tok.apply_chat_template(src['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False,**kwargs)
  assert ids==r['prompt_token_ids'],f'{pair}: prompt mismatch after date pin'
  assert 0<len(r['output_ids'])<=4096
  prepared.append(dict(**r,full_ids=ids+r['output_ids'],prompt_length=len(ids),messages=src['messages'],fingerprint=fp,source_prompts_sha=psha,imported_source_sha=source_sha,template_kwargs=kwargs,original_output_cap=4096 if pair=='T4' else None,coverage_note='Saved target trajectories, all at most4096 tokens; original T3 generation metadata omits cap. No truncation or invented EOS.'))
 assert len(prepared)==len({r['id'] for r in prepared})==4096
 for r in prepared:
  p=run(pair)/'rollouts'/(digest(r['id'])+'.json')
  if p.exists():assert read(p)['full_ids']==r['full_ids']
  else:put(p,r)
 put(run(pair)/'shared_reuse_audit.json',dict(passed=True,exact_prompts=4096,template_kwargs=kwargs,source_sha=source_sha,original_cap_verified=pair=='T4',note='T3 cap field absent; actual saved lengths all<=4096.'))
 print(pair,'Imported4096 exact saved trajectories',flush=True)
