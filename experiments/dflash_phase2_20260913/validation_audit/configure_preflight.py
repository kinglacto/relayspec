"""Run on the destination node. Preflight-only manifests, never production receipts."""
from pathlib import Path
import json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from transformers import AutoTokenizer
node=sys.argv[1];pairs=['T1','T2'] if node=='node08' else ['T3']
shared=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit')
for pair in pairs:
 c=read(R/'configs'/f'{pair}.json');c['preflight_only']=True
 if pair=='T3':
  c.update(source_model='model_staging/phase2_llama/llama8-source',target_model='model_staging/phase2_llama/llama3-target',source_draft='model_staging/phase2_llama/llama8-draft',source_model_id='unsloth/Llama-3.1-8B-Instruct',source_revision='4699cc75b550f9c6f3173fb80f4703b62d946aa5',target_revision='006f5dcd1393c3add266de40994ba96225e9689d',source_layers=[1,8,15,22,29],target_layers=[1,7,13,19,25],native_layers=[1,7,13,19,25],mask_token_id=128002)
  c['native_draft']=None;c['native_control_status']='Missing native Llama3B drafter; never substitute source draft'
  c['source_draft_revision']='content_sha256:'+sha(path(c['source_draft'])/'model.safetensors')
  c['pretrained_block_size']=10;c['block_size_deviation']='Testing same block16 recipe as Qwen; source Llama checkpoint was trained with block10'
 c['cohort_manifest']=str(shared/('T1' if pair=='T2' else pair)/'preflight_cohort.json')
 if pair=='T2':
  m=read(c['cohort_manifest']);m['original_generation_revision']=m['target_revision'];m['target_revision']=c['target_revision'];m['validation_only_borrowed_trajectories']='Qwen8B saved IDs used only for plumbing/shape validation, NOT a Qwen4B-generated training cohort';p=R/'validation_audit/T2_cohort.json';put(p,m);c['cohort_manifest']=str(p);c['training_data_released']=False
 t=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True);s=AutoTokenizer.from_pretrained(path(c['source_model']),local_files_only=True)
 audit={'same_vocab':t.get_vocab()==s.get_vocab(),'target_special_ids':t.all_special_ids,'source_special_ids':s.all_special_ids}
 assert audit['same_vocab'];assert set(t.all_special_ids)==set(s.all_special_ids)
 c['tokenizer_contract']='identical_ids'
 c['required_pin_files']={str(path(c[k])/'config.json'):sha(path(c[k])/'config.json') for k in ['target_model','source_model','source_draft']}
 family='llama' if pair=='T3' else 'qwen';warm=[];contract_checks=[]
 for task in ['math','gsm','code','chat']:
  for split in ['development','confirmation','warmup']:
   raw=[json.loads(l) for l in (shared/f'{task}_{split}.jsonl').read_text().splitlines()];converted=[]
   for x in raw:
    messages=[{'role':'user','content':x['prompt_content']}];stored=x['prompt_ids_by_family'][family]
    actual=t.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False,**({'date_string':'11 Sep 2026'} if family=='llama' else {}))
    contract_checks.append({'id':x['group_id'],'split':split,'matches':actual==stored})
    converted.append({'id':x['group_id'],'messages':messages,'prompt_token_ids':stored,'source_row_id':x['row_id']})
   dest=R/'validation_audit'/'workloads'/family/(task+'_'+split+'.json');put(dest,converted)
   if split=='development':c['eval'][task]=str(dest)
   if split=='warmup':warm+=converted
 wp=R/'validation_audit'/'workloads'/family/'warmup.json';put(wp,warm);c['warmup']=str(wp)
 audit['prompt_mismatch_count']=sum(not x['matches'] for x in contract_checks);audit['prompt_checks']=len(contract_checks)
 audit['stored_prompt_date']='11 Sep 2026' if family=='llama' else None
 put(R/'validation_audit'/f'{pair}_tokenizer.json',audit)
 if audit['prompt_mismatch_count']:print('PROMPT DIFFERENCES: preserve saved IDs',pair,audit['prompt_mismatch_count'])
 put(R/'validation_audit'/f'{pair}.json',c);print(pair,audit,flush=True)
