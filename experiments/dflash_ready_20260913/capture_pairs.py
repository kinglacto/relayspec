"""Training-only paired teacher-forced features. No decoding; base is diagnostic only."""
from pathlib import Path
import argparse,json,hashlib,sys,time,contextlib
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_transformers_20260912/upstream'))
from dflash.model import extract_context_feature
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--domain',required=True);p.add_argument('--features',required=True);p.add_argument('--out',required=True);p.add_argument('--examples',type=int,default=64);p.add_argument('--positions',type=int,default=16);a=p.parse_args()
c=json.loads(Path(a.config).read_text());pair=ROOT/c['pair'];adapter=ROOT/c['adapters'][a.domain]
layer_ids=json.loads((pair/'draft/config.json').read_text())['dflash_config']['target_layer_ids']
m=AutoModelForCausalLM.from_pretrained(pair/'target',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();m=PeftModel.from_pretrained(m,adapter,is_trainable=False).eval()
base=[];adapted=[];keys=[];sources=[];seen=set();t=time.perf_counter()
with torch.inference_mode():
 for path in sorted(Path(a.features).glob('*.pt')):
  shard=torch.load(path,weights_only=True,mmap=True);sources.append(str(path))
  for row in shard['rows']:
   ids=row['full_ids'];key=hashlib.sha256(str(ids).encode()).hexdigest();start=len(row['prompt_token_ids'])
   if key in seen or len(ids)<=start:continue
   seen.add(key);pos=torch.linspace(start,len(ids)-1,min(a.positions,len(ids)-start)).long().unique().cuda();x=torch.tensor([ids],device='cuda')
   for disabled,destination in [(False,adapted),(True,base)]:
    with m.disable_adapter() if disabled else contextlib.nullcontext():
     output=m.model.model(input_ids=x,use_cache=False,output_hidden_states=True,return_dict=True)
     h=extract_context_feature(output.hidden_states,layer_ids)[0,pos];destination.append(h.cpu());del output,h
   keys.extend(f'{key}:{int(i)}' for i in pos.cpu())
   if len(seen)>=a.examples:break
  if len(seen)>=a.examples:break
assert keys;torch.cuda.synchronize()
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
torch.save({'split':'train','adapted':torch.cat(adapted),'base':torch.cat(base),'token_keys':keys,'base_token_keys':keys,'provenance':{'sources':sources,'examples':len(seen),'positions_per_example':a.positions,'layer_ids':layer_ids,'target_adapter':str(adapter),'selection':'first distinct cached training rows; evenly spaced response positions','teacher_forced_prefill_seconds':time.perf_counter()-t,'generated_tokens':0}},out)
