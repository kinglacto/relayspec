from pathlib import Path
import json,hashlib
from transformers import AutoTokenizer
R=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_rollout_length_20260905');P=R.with_name('dflash_transfer_cost_pilot_20260905');ROOT=R.parents[1]
tok=AutoTokenizer.from_pretrained(ROOT/'model_staging/dflash_qwen3_8b/target');dst=R/'evaluation2048/dataset';dst.mkdir(exist_ok=True)
manifest={}
for split,n in [('eval',128),('dev',256)]:
 a=[json.loads(x) for x in (P/'common/dataset'/(split+'.jsonl')).read_text().splitlines()][:n]
 for x in a:
  text=x['problem']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
  x['prompt']=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  x['prompt_token_ids']=tok.encode(x['prompt'],add_special_tokens=False)
  assert len(x['prompt_token_ids'])+2048<=4096
 out=dst/(split+'.jsonl');assert not out.exists();out.write_text(''.join(json.dumps(x)+'\n' for x in a))
 manifest[split]=dict(count=len(a),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),max_prompt_tokens=max(len(x['prompt_token_ids']) for x in a))
(dst/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest)
