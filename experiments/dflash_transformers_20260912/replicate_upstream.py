"""Execute pinned upstream benchmark driver; adapt only target/data and capture raw outputs."""
from pathlib import Path
import sys,json,argparse
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
p=argparse.ArgumentParser();p.add_argument('--version',choices=['515','shared'],required=True);a=p.parse_args()
if a.version=='515':sys.path.insert(0,str(R/'runtime_515'))
sys.path.insert(0,str(R/'upstream'))
import torch,transformers,peft
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
import dflash.benchmark as benchmark
import dflash.model as model
rows=json.loads((ROOT/'experiments/dflash_auf32_20260912/setup/math_eval.json').read_text());ids=json.loads((ROOT/'experiments/dflash_auf32_20260912/setup/math_gate_ids.json').read_text());rows=[x for x in rows if x['group_id'] in ids]
if a.version=='515':assert transformers.__version__=='5.15.0'
pair=ROOT/'model_staging/dflash_qwen3_4b';adapter=ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo'
def load(target_id,draft_id,device):
 target=AutoModelForCausalLM.from_pretrained(pair/'target',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to(device).eval()
 target=PeftModel.from_pretrained(target,adapter,is_trainable=False).merge_and_unload().eval()
 draft=model.DFlashDraftModel.from_pretrained(pair/'draft',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to(device).eval()
 tokenizer=AutoTokenizer.from_pretrained(pair/'target',local_files_only=True)
 return target,draft,tokenizer
benchmark.load_transformers_models=load
benchmark.load_and_process_dataset=lambda _: [{'turns':[str(i)]} for i in range(len(rows))]
def template(tokenizer,messages,reasoning):
 i=int(messages[0]['content']);return tokenizer.apply_chat_template(rows[i]['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
benchmark.apply_chat_template=template
original=model.dflash_generate;record=[]
def capture(*args,**kwargs):
 stats=original(*args,**kwargs)
 if kwargs.get('return_stats'):
  record.append({'group_id':rows[len(record)//2]['group_id'],'block_size':kwargs['block_size'],'output_ids':stats.output_ids[0,stats.num_input_tokens:].tolist(),'num_input_tokens':stats.num_input_tokens,'time_to_first_token':stats.time_to_first_token,'time_per_output_token':stats.time_per_output_token,'acceptance_lengths':stats.acceptance_lengths})
 return stats
model.dflash_generate=capture
args=argparse.Namespace(model=str(pair/'target'),draft=str(pair/'draft'),block_size=16,dataset='gsm8k',max_samples=None,reasoning='off',temperature=0.0,top_p=1.0,top_k=0,max_new_tokens=2048)
benchmark._run_transformers(args)
result={'transformers':transformers.__version__,'torch':torch.__version__,'peft':peft.__version__,'upstream_driver_unmodified':True,'deviations':['same existing GSM8K prompts/target LoRA as prior experiments','L40S instead of H200','capture wrapper and local offline loading'],'rows':record,'agreement':sum(record[i]['output_ids']==record[i+1]['output_ids'] for i in range(0,len(record),2)),'prompts':len(rows)}
out=R/'validation'/f'upstream_driver_{a.version}.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(result,indent=2));print('EXACT',result['agreement'],len(rows),flush=True)
