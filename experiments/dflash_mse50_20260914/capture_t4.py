"""Replay source teacher at the audited shared boundaries; reuse dense target cache."""
import sys,argparse,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913/t4'))
from paths import Alignment,SOURCE,R as OLD,mse_blocks
import torch
from transformers import AutoModelForCausalLM
p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
root=HERE/'t4';align=root/('alignment' if a.full else 'alignment_gate');out=root/('cache' if a.full else 'preflight_cache');out.mkdir(parents=True,exist_ok=True)
if a.full:assert (HERE/'validation/T4_capture_approved.json').exists()
meta=json.loads((align/'summary.json').read_text());assert meta['complete'];cache=Alignment();rows=json.loads((OLD/'data/rollouts.json').read_text())
model=AutoModelForCausalLM.from_pretrained(SOURCE,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();audit=[]
with torch.inference_mode():
 for i in meta['indices']:
  dest=out/f'{i}_source.pt'
  if dest.exists():continue
  spec=json.loads((align/f'{i}.json').read_text());v=cache[i];assert spec['group_id']==rows[i]['group_id']
  assert spec['token_hash']==hashlib.sha256(json.dumps(rows[i]['full_ids']).encode()).hexdigest()
  assert spec['source_hash']==hashlib.sha256(json.dumps(v['source_ids']).encode()).hexdigest()
  h=model(torch.tensor([v['source_ids']],device='cuda'),output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
  # Existing cache supplied labels at the original response-only sample.
  oldbs=mse_blocks(cache,i);old=torch.load(OLD/f'cache/{i}_source.pt',weights_only=True)
  check=torch.cat([h[k+1][0,[b['source_anchor'] for b in oldbs]] for k in [1,9,17,25,33]],-1).cpu()
  error=float((check.float()-old.float()).norm()/old.float().norm().clamp_min(1e-9));assert error==0
  features=torch.cat([h[k+1][0,[b['source_anchor'] for b in spec['pairs']]] for k in [1,9,17,25,33]],-1).cpu().contiguous();assert torch.isfinite(features).all()
  tmp=dest.with_suffix('.tmp');torch.save(features,tmp);tmp.replace(dest)
  audit.append({'index':i,'positions':len(spec['pairs']),'old_source_relative_error':error})
  if len(audit)%32==0:print('CAPTURE',len(audit),flush=True)
(out/'manifest.json').write_text(json.dumps({'indices':meta['indices'],'complete':True,'audit':audit,'target_cache':str(OLD/'cache'),'source_storage':'audited 50% prompt/response shared boundaries'},indent=2))
