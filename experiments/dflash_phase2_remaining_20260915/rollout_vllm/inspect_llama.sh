#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
/home/yashas.kotre/opsd/.venv/bin/python - <<'PY'
from contract import *
from transformers import AutoTokenizer
for pair,prefix in [('T3','preflight_vllm_date11_'),('T4','preflight_vllm_')]:
 tok=AutoTokenizer.from_pretrained(resolve(config(pair)['target_model']),local_files_only=True)
 for cap in [64,4096]:
  m=read(run(pair)/(prefix+str(cap))/'manifest.json');assert m['complete']
  for f in m['files']:
   r=read(f);assert r['full_ids']==r['prompt_token_ids']+r['output_ids'];assert r['finish_reason'] in ['stop','length'];assert 0<len(r['output_ids'])<=cap
   assert r['finish_reason']!='length' or len(r['output_ids'])==cap
   text=tok.decode(r['output_ids']);print(pair,cap,len(r['output_ids']),r['finish_reason'],repr(text[:450]),'END',repr(text[-150:]),flush=True)
PY
