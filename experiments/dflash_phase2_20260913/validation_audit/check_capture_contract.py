from pathlib import Path
import sys,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import torch
from transformers import AutoModel
pair=sys.argv[1];c=read(R/'validation_audit'/f'{pair}.json');m=read(path(c['cohort_manifest']));row=m['rows'][-1];saved=read(path(row['tokens_file']));ids=torch.tensor([saved['full_ids']],device='cuda');cut=min(ids.shape[1]-1,saved['prompt_length']+16);report={'pair':pair,'full_length':ids.shape[1],'prefix_length':cut,'roles':{}}
for role in ['target','source']:
 model=AutoModel.from_pretrained(path(c[role+'_model']),dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();layers=c[role+'_layers'];seen={};handles=[]
 for i in layers:
  def hook(module,args,out,i=i):seen[i]=out[0] if isinstance(out,tuple) else out
  handles.append(model.layers[i].register_forward_hook(hook))
 with torch.inference_mode():
  full=model(ids,use_cache=False,output_hidden_states=True);offset=all(torch.equal(seen[i],full.hidden_states[i+1]) for i in layers);h=torch.cat([full.hidden_states[i+1][:,:cut] for i in layers],-1).float();del full;seen.clear()
  prefix=model(ids[:,:cut],use_cache=False,output_hidden_states=True);hp=torch.cat([prefix.hidden_states[i+1] for i in layers],-1).float();rel=float((h-hp).square().sum()/hp.square().sum());finite=bool(torch.isfinite(hp).all());changed=ids.clone();changed[:,cut:]=changed[:,cut:].flip(1);alternate=model(changed,use_cache=False,output_hidden_states=True);ha=torch.cat([alternate.hidden_states[i+1][:,:cut] for i in layers],-1).float();future_equal=torch.equal(h,ha);future_mse=float((h-ha).square().sum()/h.square().sum());report['roles'][role]={'block_output_offset_exact':offset,'different_shape_prefix_relative_mse':rel,'different_shape_strict_threshold_pass':rel<1e-5,'same_shape_future_change_prefix_exact':future_equal,'same_shape_future_change_relative_mse':future_mse,'finite':finite,'passed':offset and finite and future_equal};del alternate,ha,changed
 for handle in handles:handle.remove()
 del model,prefix,h,hp;seen.clear();gc.collect();torch.cuda.empty_cache()
report['passed']=all(x['passed'] for x in report['roles'].values());put(R/'validation_audit'/f'{pair}_capture_contract.json',report);print(report)
