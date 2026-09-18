#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/yashas.kotre/opsd/.venv/bin/python - <<'AUDIT'
from contract import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(resolve(config('T2')['target_model']),local_files_only=True)
for f in sorted((run('T2')/'preflight_rollouts').glob('*.json')):
 d=read(f)
 if 'output_ids' not in d:continue
 print(d['id'], 'PROMPT:',tok.decode(d['prompt_token_ids']), '\nRESPONSE:',tok.decode(d['output_ids']),flush=True)
AUDIT
