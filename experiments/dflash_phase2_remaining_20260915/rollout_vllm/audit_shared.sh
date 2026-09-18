#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/yashas.kotre/opsd/.venv/bin/python - <<'PY'
from contract import *
from transformers import AutoTokenizer
prompts={r['id']:r for r in read(HERE/'prompts.json')['rows']}
for pair in ['T3','T4']:
 tok=AutoTokenizer.from_pretrained(resolve(config(pair)['target_model']),local_files_only=True);data=read(run(pair)/'shared_candidates.json');bad=[]
 for r in data['rows']:
  expected=tok.apply_chat_template(prompts[r['id']]['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
  if expected!=r['prompt_token_ids']:
   bad.append(r['id'])
   if len(bad)==1:print(pair,'EXPECTED:',tok.decode(expected[:100]),'SAVED:',tok.decode(r['prompt_token_ids'][:100]),flush=True)
 result=dict(rows=len(data['rows']),exact_prompts=len(data['rows'])-len(bad),disagreements=bad)
 put(run(pair)/'shared_prompt_audit.json',result);print(pair,len(data['rows']),'rows',len(bad),'prompt mismatches',flush=True)
PY
