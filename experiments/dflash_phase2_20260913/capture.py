"""One-time Transformers paired prefill; target dense, source selected positions only."""
import argparse,time
import torch
from common import *
from data import cohort,positions

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--examples',type=int,default=4096);a=p.parse_args();c=config(a.config)
 require_same_tokens(c)
 if not a.preflight:release(c,'capture')
 total_started=time.perf_counter()
 from transformers import AutoModel,AutoTokenizer
 target_tok=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True)
 source_tok=AutoTokenizer.from_pretrained(path(c['source_model']),local_files_only=True)
 assert target_tok.get_vocab()==source_tok.get_vocab(),'Token IDs differ; no source-ID fallback'
 assert target_tok.all_special_ids==source_tok.all_special_ids,'Special token contract differs'
 target=AutoModel.from_pretrained(path(c['target_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 source=AutoModel.from_pretrained(path(c['source_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 rows=cohort(c,8 if a.preflight else a.examples);out=path(c['cache_root']);out=out/'preflight' if a.preflight else out;out.mkdir(parents=True,exist_ok=True)
 t0=time.perf_counter();completed=0
 def features(model,ids,layers):
  # Transformer output_hidden_states index 0 is input embedding, block i is i+1.
  assert all(0<=i<model.config.num_hidden_layers-1 for i in layers),'Post-final-norm collection needs an explicit contract'
  output=model(input_ids=ids,use_cache=False,output_hidden_states=True)
  return {i:output.hidden_states[i+1][0] for i in layers}
 for row in rows:
  saved=read(path(row['tokens_file']));ids=saved['full_ids'];prompt=saved['prompt_length']
  assert digest(ids)==row['token_hash'];assert 0<prompt<len(ids)<=c['max_context'];assert len(ids)-prompt<=4096
  dest=out/(digest(row['id'])+'.pt')
  if dest.exists():
   old=torch.load(dest,weights_only=True,mmap=True)
   assert old['contract_sha256']==revision(c) and old['token_hash']==row['token_hash'];completed+=1;continue
  pos=positions(ids,prompt);assert pos,'Empty response supervision'
  with torch.inference_mode():
   x=torch.tensor([ids],device='cuda');target_states=features(target,x,sorted(set(c['target_layers']+c['native_layers'])));source_states=features(source,x,c['source_layers'])
   ht=torch.cat([target_states[i] for i in c['target_layers']],-1);hs=torch.cat([source_states[i][pos] for i in c['source_layers']],-1)
   cpu_ht=ht.cpu();cpu_hn=cpu_ht if c['native_layers']==c['target_layers'] else torch.cat([target_states[i] for i in c['native_layers']],-1).cpu()
   payload={'id':row['id'],'full_ids':ids,'prompt_length':prompt,'positions':pos,'target_context':cpu_ht,'native_context':cpu_hn,'paired_target':ht[pos].cpu(),'paired_source':hs.cpu(),'token_hash':row['token_hash'],'contract_sha256':revision(c),'backend':'transformers_sdpa','hidden_state_offset':1}
   assert all(torch.isfinite(payload[k]).all() for k in ['target_context','native_context','paired_target','paired_source'])
  tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest);completed+=1
  put(out/'progress.json',{'completed':completed,'total':len(rows),'elapsed_seconds':time.perf_counter()-t0})
 put(out/'summary.json',{'complete':True,'examples':completed,'prefill_and_persistence_seconds':time.perf_counter()-t0,'wall_seconds':time.perf_counter()-total_started,'generated_tokens':0,'contract_sha256':revision(c),'code_sha256':code_hashes()})
if __name__=='__main__':main()
