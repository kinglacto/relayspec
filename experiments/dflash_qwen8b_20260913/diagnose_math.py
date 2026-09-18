"""Bounded active-adapter AR check of repetition; never a base-target benchmark."""
from pathlib import Path
import json,torch,argparse
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
R=Path(__file__).resolve().parent;root=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--adapter',default='model_staging/qwen3_8b_loras/gsm8k');p.add_argument('--out',default='math_ar_diagnosis.json');a=p.parse_args()
base=root/'model_staging/dflash_qwen3_8b/target';adapter=root/a.adapter
t=AutoTokenizer.from_pretrained(base,local_files_only=True)
m=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();m=PeftModel.from_pretrained(m,adapter,is_trainable=False).eval()
rows=json.loads((root/'experiments/dflash_ready_20260913/setup/qwen8b_data/math_train.json').read_text())[:2];out=[]
with torch.inference_mode():
 for mode in ['unmerged','merged']:
  if mode=='merged':m=m.merge_and_unload().eval()
  for i,row in enumerate(rows):
   for template in ['chat','plain']:
    messages=row['messages'];text=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False) if template=='chat' else messages[-1]['content']
    ids=t(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
    v=m.generate(ids,max_new_tokens=256,do_sample=False,pad_token_id=t.eos_token_id)[0,ids.shape[1]:].tolist()
    out.append(dict(mode=mode,template=template,index=i,output_ids=v,text=t.decode(v)))
(R/'setup'/a.out).write_text(json.dumps(out,indent=2))
