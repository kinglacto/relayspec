from pathlib import Path
import json,torch,argparse
from transformers import AutoTokenizer
R=Path(__file__).resolve().parent;root=R.parents[1];out=[]
p=argparse.ArgumentParser();p.add_argument('--domain');a=p.parse_args()
for d,tp in [('math','model_staging/dflash_qwen3_8b/target'),('codealpaca','model_staging/qwen3_8b_loras/codealpaca')]:
 if a.domain and d!=a.domain:continue
 t=AutoTokenizer.from_pretrained(root/tp,local_files_only=True)
 selected={f"{x['source_index']:05d}" for x in json.loads((R/f'setup/{d}_gate.json').read_text())['records']}
 for meta in sorted((R/'features'/d).glob('*.json')):
  if meta.stem not in selected:continue
  x=torch.load(meta.with_suffix('.pt'),map_location='cpu',weights_only=False,mmap=True)['rows'][0];ids=x['full_ids'][len(x['prompt_token_ids']):]
  out.append(dict(domain=d,index=meta.stem,n=len(ids),unique=len(set(ids)),prompt=t.decode(x['prompt_token_ids']),text_start=t.decode(ids[:400]),text_end=t.decode(ids[-100:])))
(R/'setup'/('gate_audit_text.json' if not a.domain else a.domain+'_gate_audit_text.json')).write_text(json.dumps(out,indent=2))
