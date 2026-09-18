"""Pinned local acquisition only; tensor inspection never executes repository code."""
import concurrent.futures,datetime,hashlib,json,re,urllib.request,time
from pathlib import Path
import torch
from safetensors import safe_open
R=Path(__file__).resolve().parent
REPOS={'translation':'Neobe/dhivehi-en-qwen3-4b-lora-paragraph','creative_writing':'TanXS/Qwen3-4B-LoRA-ZH-WebNovelty-v0.0','function_calling':'minpeter/LoRA-Qwen3-4b-v1-iteration-02-sf-apigen-02'}
BASE='Qwen/Qwen3-4B';BASE_REV='1cfa9a7208912126459214e8b04321603b3df60c'
ALLOW={'README.md','adapter_config.json','adapter_model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','chat_template.jinja','config.json','LICENSE','LICENSE.md','LICENSE.txt','NOTICE','training_config.json'}
def get(url):
 for attempt in range(4):
  try:return urllib.request.urlopen(url,timeout=60).read()
  except Exception:
   if attempt==3:raise
   time.sleep(2**attempt)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while block:=f.read(4*1024*1024):h.update(block)
 return h.hexdigest()
def fetch(repo,rev,f,dst):
 name=f['rfilename'];p=dst/name;expected=f.get('lfs',{}).get('sha256')
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part')
  with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=120) as response,tmp.open('wb') as out:
   while block:=response.read(4*1024*1024):out.write(block)
  assert tmp.stat().st_size==f['size'],(name,tmp.stat().st_size,f['size'])
  if expected:assert digest(tmp)==expected,name
  tmp.replace(p)
 h=digest(p);assert p.stat().st_size==f['size']
 if expected:assert h==expected
 return {'file':name,'bytes':p.stat().st_size,'sha256':h,'upstream_lfs_sha256':expected}
def acquire(item):
 name,repo=item;dst=R/name;dst.mkdir(exist_ok=True)
 infofile=dst/'source_info.json'
 if infofile.exists():info=json.loads(infofile.read_text())
 else:
  info=json.loads(get('https://huggingface.co/api/models/'+repo+'?blobs=true'));infofile.write_text(json.dumps(info,indent=2))
 rev=info['sha'];files={x['rfilename']:x for x in info['siblings']}
 cfg=json.loads(get(f'https://huggingface.co/{repo}/resolve/{rev}/adapter_config.json'))
 assert cfg['base_model_name_or_path']==BASE and cfg['peft_type']=='LORA'
 assert not cfg.get('modules_to_save') and cfg['bias']=='none'
 assert not any(cfg.get(x) for x in ('use_dora','use_rslora','rank_pattern','alpha_pattern','layer_replication','alora_invocation_tokens'))
 selected=[x for x in files.values() if x['rfilename'] in ALLOW]
 assert {'adapter_config.json','adapter_model.safetensors','README.md'}<=set(files)
 print('Downloading',repo,rev,flush=True)
 records=[fetch(repo,rev,x,dst) for x in selected]
 basecfg=json.loads((R.parent/'dflash_qwen3_4b/target/config.json').read_text());h=basecfg['hidden_size'];q=basecfg['num_attention_heads']*basecfg['head_dim'];kv=basecfg['num_key_value_heads']*basecfg['head_dim'];m=basecfg['intermediate_size'];rank=cfg['r']
 dims={'q_proj':(q,h),'k_proj':(kv,h),'v_proj':(kv,h),'o_proj':(h,q),'gate_proj':(m,h),'up_proj':(m,h),'down_proj':(h,m)}
 tensors=[];seen=set();nonzero_b=0
 with safe_open(dst/'adapter_model.safetensors',framework='pt',device='cpu') as f:
  for k in f.keys():
   match=re.fullmatch(r'base_model.model.model.layers.(\d+).(self_attn|mlp).(\w+).lora_([AB]).weight',k);assert match,k
   layer,kind,module,side=match.groups();layer=int(layer);assert 0<=layer<basecfg['num_hidden_layers'] and module in cfg['target_modules']
   assert kind==('self_attn' if module in ('q_proj','k_proj','v_proj','o_proj') else 'mlp')
   t=f.get_tensor(k);out,inp=dims[module];assert tuple(t.shape)==((rank,inp) if side=='A' else (out,rank)),(k,t.shape)
   assert torch.isfinite(t).all(),k
   nz=bool(torch.count_nonzero(t));nonzero_b+=int(side=='B' and nz)
   seen.add((layer,module,side));tensors.append({'key':k,'shape':list(t.shape),'dtype':str(t.dtype),'nonzero':nz})
 assert seen=={(l,m,s) for l in range(basecfg['num_hidden_layers']) for m in cfg['target_modules'] for s in ('A','B')}
 assert nonzero_b>0
 tokencheck='not_present'
 if (dst/'tokenizer.json').exists():
  a=json.loads((dst/'tokenizer.json').read_text());b=json.loads((R.parent/'dflash_qwen3_4b/target/tokenizer.json').read_text())
  assert a['model']==b['model'] and a['added_tokens']==b['added_tokens'],'Tokenizer vocabulary/token-ID mismatch'
  tokencheck='model_and_added_token_ids_identical_to_staged_base'
 validation={'structural_checks_passed':True,'tensor_count':len(tensors),'nonzero_B_matrices':nonzero_b,'tokenizer_check':tokencheck,'tensors':tensors,'inference_tested':False,'task_quality_verified':False,'base_revision_declared_by_author':cfg.get('revision'),'exact_training_base_commit_verified':cfg.get('revision')==BASE_REV}
 (dst/'validation.json').write_text(json.dumps(validation,indent=2))
 print('Validated',name,len(tensors),'tensors',flush=True)
 return {'name':name,'repo':repo,'revision':rev,'rank':rank,'alpha':cfg['lora_alpha'],'files':records,'total_bytes':sum(x['bytes'] for x in records),'structural_checks_passed':True,'task_quality_verified':False,'base_revision_declared_by_author':cfg.get('revision')}
if __name__=='__main__':
 torch.set_num_threads(2)
 with concurrent.futures.ThreadPoolExecutor(3) as pool:adapters=list(pool.map(acquire,REPOS.items()))
 manifest={'base_model':BASE,'our_base_revision':BASE_REV,'downloaded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'adapters':adapters,'total_upstream_bytes':sum(x['total_bytes'] for x in adapters),'base_commit_caveat':'Authors declare correct base repository but do not pin its training commit; structural compatibility is verified, exact training commit is not.','scope':'acquisition only; no GPU inference, training, or task quality conclusions','complete':True}
 (R/'manifest.json').write_text(json.dumps(manifest,indent=2));print('DONE bytes',manifest['total_upstream_bytes'],flush=True)
