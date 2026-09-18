"""Use publisher CodeAlpaca prompt strings and native train/test splits."""
from common import *
import pyarrow.parquet as pq
import random
from transformers import AutoTokenizer
SYSTEM='You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.'
def main():
 tok=AutoTokenizer.from_pretrained(R.parent/'dflash_nanocoder_20260909/adapter',local_files_only=True);splits={};excluded=[]
 for split in ['train','test']:
  data=pq.read_table(R.parent/f'dflash_nanocoder_20260909/dataset/data/{split}-00000-of-00001.parquet').to_pylist();out=[];seen=set()
  for i,x in enumerate(data):
   if not isinstance(x['prompt'],str) or not x['prompt'].strip():excluded.append({'split':split,'index':i,'reason':'empty/unresolved prompt'});continue
   digest=hashlib.sha256(x['prompt'].strip().encode()).hexdigest()
   if digest in seen:continue
   seen.add(digest);messages=[{'role':'system','content':SYSTEM},{'role':'user','content':x['prompt']}]
   ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
   assert tok.decode(ids).endswith('<think>\n\n</think>\n\n')
   if len(ids)>3072:excluded.append({'split':split,'index':i,'reason':'over3072 prompt tokens; no truncation'});continue
   out.append({'group_id':f'nanocoder/{split}/{i}','messages':messages,'reference':x['completion'],'source_index':i,'source_split':split,'prompt_sha256':digest,'prompt_tokens':len(ids)})
  random.Random(20260909).shuffle(out);splits[split]=out
 train_hashes={x['prompt_sha256'] for x in splits['train']};evaluation=[x for x in splits['test'] if x['prompt_sha256'] not in train_hashes][:128];pool=splits['train'];ext=sorted(pool,key=lambda x:x['prompt_tokens']);first=[ext[0],ext[-1]];train=(first+[x for x in pool if x not in first])[:18016]
 assert len(train)==18016 and len(evaluation)==128 and not ({x['prompt_sha256'] for x in train}&{x['prompt_sha256'] for x in evaluation})
 assert train[:4096]==json.loads((R.parent/'dflash_nanocoder_20260909/setup/train.json').read_text())
 assert evaluation==json.loads((R.parent/'dflash_nanocoder_20260909/setup/eval.json').read_text())
 for name,data in [('train',train),('eval',evaluation)]:put(R/f'setup/{name}.json',data)
 put(R/'setup/data_contract.json',{'dataset':'HuggingFaceH4/CodeAlpaca_20K','revision':'798c567f69c8f4b12fc191015e59ee34e9afe00d','upstream_preprocessing':'Published prompt=instruction.strip()+newline+input.strip(); publisher 90/10 split seed42. Use released parquet prompt verbatim.','selection':'Within-split shuffle seed20260909; prompt dedup; exclude eval prompts present anywhere in source train;18016 train,128 test; shortest/longest train prompts first','target_training_overlap':'Unknown; publisher lists this source. Mapper-held-out only, not independently held-out target accuracy. Exact private mixture unavailable.','prompt_contract':SYSTEM+' + verbatim publisher prompt; released adapter template, enable_thinking=False','train_response_cap':16384,'eval_response_cap':2048,'train_count':18016,'eval_count':128,'excluded':excluded,'manual_data_gate_pending':True,'verifier':'Exact same adapted-target AR token IDs and finish reason; source answers are not correctness labels','deployment':'No deployment in this scaling study'})
 print('DATA_READY',len(train),len(evaluation))
if __name__=='__main__':main()
