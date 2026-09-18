"""Phase1 active-LoRA targets; only new adapters evaluated, saved controls reused."""
import argparse,json,sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
import torch
from peft import PeftModel
from transformers import AutoTokenizer,AutoModelForCausalLM
sys.path.insert(0,str(HERE))
from modules import IdentityMapper,MLPInference
p=argparse.ArgumentParser();p.add_argument('--domain',choices=['math','kicad','nanocoder'],required=True);p.add_argument('--kind',choices=['mlp','eagle'],required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args();assert 0<=a.worker<a.workers
def read(p):return json.loads(Path(p).read_text())
d=a.domain;c=read(ROOT/'experiments/dflash_ready_20260913/setup/qwen4b.json');source=ROOT/'experiments/dflash_auf32_20260912/setup';pair=ROOT/c['pair'];adapter=ROOT/c['adapters'][d]
if not a.preflight:
 gate=read(HERE/'validation'/f'{d}_{a.kind}_eval.json');assert gate['passed'] and gate['manual_audit']
rows=read(source/f'{d}_eval.json');warm=read(source/f'{d}_train.json')[:2];assert len(rows)==128
if a.preflight:
 selected=read(source/f'{d}_gate_ids.json');rows=[r for r in rows if r['group_id'] in selected];assert rows
cap=64 if a.preflight else 8192 if d=='kicad' else 2048
tok=AutoTokenizer.from_pretrained(ROOT/c['tokenizers'][d],local_files_only=True)
def inputs(row):return tok(tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids.cuda()
torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False
if a.kind=='mlp':
 sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
 from dflash.model import DFlashDraftModel,dflash_generate
 from dflash.benchmark import stop_token_ids
 target=AutoModelForCausalLM.from_pretrained(pair/'target',torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 target=PeftModel.from_pretrained(target,adapter,is_trainable=False).merge_and_unload().eval()
 draft=DFlashDraftModel.from_pretrained(pair/'draft',torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 export=HERE/('validation_fits/mlp' if a.preflight else 'mlp')/'exports'/d/'maps_full'
 state=torch.load(export/'mapper.pt',map_location='cuda',weights_only=True);m=IdentityMapper(state['fusion'],5,mlp=True).cuda();m.load_state_dict(state);draft.fc=MLPInference(m).cuda();stops=stop_token_ids(target,tok)
else:
 sys.path.insert(0,str(ROOT/'experiments/dflash_ready_20260913/compat/EAGLE'))
 from eagle.model.ea_model import EaModel
 from safetensors.torch import load_file
 model=EaModel.from_pretrained(base_model_path=str(pair/'target'),ea_model_path=str(ROOT/c['eagle']),total_token=60,depth=7,top_k=10,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
 model.base_model=PeftModel.from_pretrained(model.base_model,adapter,is_trainable=False).merge_and_unload().eval();model.tokenizer=tok
 export=HERE/'eagle'/('validation_fits' if a.preflight else '')/'exports'/d
 state=load_file(str(export/'model.safetensors'));model.ea_layer.fc.weight.data.copy_(state['fc.weight'].to('cuda'))
capacity=max(inputs(r).shape[1] for r in rows+warm)+(8192 if d=='kicad' else 2048)+92
@torch.inference_mode()
def generate(row,limit):
 ids=inputs(row)
 if a.kind=='mlp':
  s=dflash_generate(draft,target,ids,limit,stops,0,1,0,block_size=16,return_stats=True)
  return dict(output_ids=s.output_ids[0,ids.shape[1]:].tolist(),acceptance_lengths=s.acceptance_lengths,verification_steps=len(s.acceptance_lengths))
 out,new,index=model.eagenerate(ids,temperature=0,top_p=1,top_k=0,max_new_tokens=limit,max_length=capacity,log=True)
 return dict(output_ids=out[0,ids.shape[1]:].tolist(),accepted_new_tokens_upstream=int(new),verification_steps=int(index)+1)
for r in warm:generate(r,64)
dest=HERE/('validation_eval' if a.preflight else 'measurements')/(f'{d}_{a.kind}.json' if a.workers==1 else f'{d}_{a.kind}_part{a.worker}.json');dest.parent.mkdir(parents=True,exist_ok=True)
result=dict(worker=a.worker,workers=a.workers,complete=False,domain=d,kind=a.kind,target_adapter=str(adapter),cap=cap,preflight=a.preflight,rows=[],timing='CUDA-synchronized full request, excluded two warmups',output_contract='DFlash canonical cap; EAGLE upstream raw tail/count convention as existing Phase1 controls',export_sha256=hashlib.sha256((export/('mapper.pt' if a.kind=='mlp' else 'model.safetensors')).read_bytes()).hexdigest())
for row in rows[a.worker::a.workers]:
 torch.cuda.synchronize();start=time.perf_counter();v=generate(row,cap);torch.cuda.synchronize();seconds=time.perf_counter()-start
 v.update(group_id=row['group_id'],seconds=seconds,tokens_per_second=len(v['output_ids'])/seconds,text=tok.decode(v['output_ids']));result['rows'].append(v);dest.write_text(json.dumps(result,indent=2))
result['complete']=True;dest.write_text(json.dumps(result,indent=2))
