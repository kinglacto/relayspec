"""Import explicitly audited saved target trajectories, never silently regenerate.
Input: JSON {target_revision,response_cap,rows:[{id,prompt_token_ids,output_ids}]}.
The source JSON hash and original provenance remain attached to each record.
"""
from contract import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--input',type=Path,required=True);a=p.parse_args();assert a.pair!='T1'
from transformers import AutoTokenizer
c=config(a.pair);d=read(a.input);assert d['target_revision']==c['target_revision'] and d['response_cap']==4096
prompts=read(HERE/'prompts.json')['rows'];byid={r['id']:r for r in prompts};tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True)
assert len({r['id'] for r in d['rows']})==len(d['rows'])
for r in d['rows']:
 src=byid[r['id']];expected=tok.apply_chat_template(src['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False);assert expected==r['prompt_token_ids'],'Saved prompt differs from selected target template'
 assert 0<len(r['output_ids'])<=4096
 out=run(a.pair)/'rollouts'/(digest(r['id'])+'.json');row=dict(r,full_ids=expected+r['output_ids'],prompt_length=len(expected),messages=src['messages'],fingerprint=fingerprint(a.pair),source_prompts_sha=sha(HERE/'prompts.json'),imported_from=str(a.input),imported_source_sha=sha(a.input),original_provenance=d.get('provenance'))
 if out.exists():assert read(out)['full_ids']==row['full_ids']
 else:put(out,row)
print('Imported',len(d['rows']),'audited trajectories; generation resumes missing selected IDs only')
