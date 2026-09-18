"""Transformers reconstruction on saved trajectories; never generates tokens."""
from paths import *
import argparse,torch,gc
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.handoff_transfer.cross.alignment import aligned_blocks
p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
if a.full:assert (R/'full_authorization.json').exists(),'No full extraction authorized'
rows=json.loads((R/'data/rollouts.json').read_text());cached=Alignment();order=sorted(range(len(rows)),key=lambda i:len(rows[i]['full_ids']));selected=list(range(len(rows))) if a.full else [order[i] for i in [0,1,1024,2048,3072,4093,4094,4095]]
out=R/('cache' if a.full else 'preflight_cache');out.mkdir(exist_ok=True)
s=AutoTokenizer.from_pretrained(SOURCE);t=AutoTokenizer.from_pretrained(TARGET);audit=[]
for i in selected:
 row=rows[i];v=cached[i];assert row['group_id']==v['group_id'];ids=row['full_ids']
 # Recheck representative stored boundaries rather than O(L^2) retokenizing every position.
 ks=[b['target_anchor'] for b in v['blocks']];test=aligned_blocks(ids,len(row['prompt_token_ids']),s,t,candidate_positions=ks[::max(1,len(ks)//32)])
 by={b['target_anchor']:b for b in v['blocks']};assert test['source_ids']==v['source_ids'];assert all(b==by[b['target_anchor']] for b in test['blocks'])
 audit.append({'id':row['group_id'],'tokens':len(ids),'eligible_anchors':len(ks),'checked':len(test['blocks'])})
put(out/'alignment_audit.json',audit)
for label,model_path,layers in [('target',TARGET,[1,8,15,22,29]),('source',SOURCE,[1,9,17,25,33])]:
 model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 for i in selected:
  file=out/f'{i}_{label}.pt'
  if file.exists():continue
  ids=rows[i]['full_ids'] if label=='target' else cached[i]['source_ids']
  with torch.inference_mode():h=model(torch.tensor([ids],device='cuda'),output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states;features=torch.cat([h[k+1][0] for k in layers],-1).cpu()
  if label=='source':features=features[[b['source_anchor'] for b in mse_blocks(cached,i)]]
  torch.save(features,file);print(label,i,len(ids),flush=True)
 del model,h;gc.collect();torch.cuda.empty_cache()
put(out/'manifest.json',{'indices':selected,'backend':'transformers','target_layers':[1,8,15,22,29],'source_layers':[1,9,17,25,33],'preflight':not a.full,'source_storage':'mse_blocks_seed42_plus_record_index'})
