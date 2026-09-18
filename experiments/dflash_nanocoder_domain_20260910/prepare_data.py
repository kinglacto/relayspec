"""Declared publisher-style approximation; source prompts, no target answers as inputs."""
from common import *
import re,random,collections
from transformers import AutoTokenizer
SOURCE_ID='TokenBender/code_instructions_122k_alpaca_style'
REV='19b59da67914b5fb2e0a5dff937e9917c0cfb7e4'
SYSTEM='You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.'
PATTERNS={
 'bug':r'\b(debug|bug|buggy|fix|error|exception|incorrect|failing)\b',
 'frontend':r'\b(react|next\.js|nextjs|html|css|frontend|front.end|tailwind|webpage|web page|vue|angular)\b',
 'backend':r'\b(backend|back.end|fastapi|express\.js|django|flask|postgresql|mongodb|restful|rest api|jwt|authentication|api endpoint)\b',
 'agent':r'\b(refactor|code review|review the code|unit tests?|test cases?|debug|bug|fix)\b'}
QUOTAS={'agent':1600,'frontend':1400,'backend':600,'bug':400}
def candidates(x):
 t=x['instruction'].lower().split('```')[0][:200]
 out=[k for k,v in PATTERNS.items() if k!='bug' and re.search(v,t)]
 if re.search(r'\b(debug|bugs?|buggy|fix|repair)\b|^(edit|correct).*\b(code|program|function|script)\b|^(identify|find).*\b(error|bug)\b',t.strip()):out.append('bug')
 return out
def main():
 source=R/'source/code_instructions_120k.json';raw=json.loads(source.read_text());print('SOURCE_ROWS',len(raw),flush=True)
 tok=AutoTokenizer.from_pretrained(R.parent/'dflash_nanocoder_20260909/adapter',local_files_only=True)
 existing=json.loads((R.parent/'dflash_nanocoder_20260909/setup/eval.json').read_text())
 control=json.loads((R.parent/'dflash_nanocoder_scale_20260909/setup/train.json').read_text())[:4000]
 forbidden={hashlib.sha256(x['messages'][-1]['content'].strip().encode()).hexdigest() for x in existing+json.loads((R.parent/'dflash_nanocoder_scale_20260909/setup/train.json').read_text())}
 pools={k:[] for k in QUOTAS};excluded=collections.Counter();seen=set();audit=[]
 order=list(range(len(raw)));random.Random(20260910).shuffle(order)
 for i in order:
  x=raw[i]
  if not all(isinstance(x.get(k),str) for k in ['instruction','input','output']):excluded['schema']+=1;continue
  if not re.match(r'^(?:please\s+)?(?:edit|identify|find|create|write|implement|build|generate|develop|design|construct|refactor|review|debug|fix|correct|repair|optimize|convert|explain)\b',x['instruction'].strip(),re.I):excluded['unclear_task_contract']+=1;continue
  labels=candidates(x)
  # Unambiguous specialized domains first; bug/review bucket priority is explicit.
  specialized=[k for k in labels if k in ['frontend','backend']]
  if len(specialized)>1:excluded['ambiguous_frontend_backend']+=1;continue
  domain=specialized[0] if specialized else ('bug' if 'bug' in labels else ('agent' if 'agent' in labels else None))
  if domain is None:domain='agent'
  if len(pools[domain])>=QUOTAS[domain]+32:continue
  text=x['instruction'].strip()+ ('\n'+x['input'].strip() if x['input'].strip() else '')
  digest=hashlib.sha256(text.encode()).hexdigest()
  if digest in seen or digest in forbidden:excluded['duplicate_or_control_overlap']+=1;continue
  source_text=text
  if domain=='agent':text='Review the following self-contained programming task. Propose an implementation or patch and test cases. Use sections Action, Patch, and Tests. Do not assume access to external files or tools.\n\nTask:\n'+text
  msgs=[{'role':'system','content':SYSTEM},{'role':'user','content':text}]
  ids=tok.apply_chat_template(msgs,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
  if len(ids)>3072:excluded['prompt_over3072']+=1;continue
  if re.search(r'\b(attached|attachment|image above|following repository|current directory)\b',text,re.I):excluded['missing_external_context']+=1;continue
  seen.add(digest);pools[domain].append({'group_id':f'nano_mixture/{REV}/{i}','messages':msgs,'reference':x['output'],'domain':domain,'source_id':SOURCE_ID,'source_revision':REV,'source_index':i,'prompt_sha256':digest,'prompt_tokens':len(ids),'selection_matches':labels,'source_prompt':source_text,'synthetic_instruction':domain=='agent'})
  if all(len(pools[k])>=QUOTAS[k]+32 for k in pools):break
 print('COUNTS', {k:len(v) for k,v in pools.items()},dict(excluded),flush=True)
 put(R/'validation/candidate_counts.json',{'counts':{k:len(v) for k,v in pools.items()},'excluded':dict(excluded)})
 assert all(len(pools[k])>=QUOTAS[k]+32 for k in pools),'Insufficient pool; no duplication or silent quota changes'
 train=[];evaluation=[]
 for k in QUOTAS:
  evaluation+=pools[k][:32];train+=pools[k][32:32+QUOTAS[k]]
 random.Random(42).shuffle(train);random.Random(42).shuffle(evaluation)
 for n,x in [('mixture_train',train),('mixture_eval',evaluation),('control_train',control),('control_eval',existing)]:put(R/'setup'/f'{n}.json',x)
 audit=[next(x for x in evaluation if x['domain']==k) for k in QUOTAS]
 audit += [max([x for x in train if x['domain']==k],key=lambda x:x['prompt_tokens']) for k in QUOTAS]
 put(R/'validation/manual_examples.json',audit)
 put(R/'setup/data_contract.json',{'source':SOURCE_ID,'revision':REV,'source_sha256':sha(source),'quotas':QUOTAS,'evaluation_per_domain':32,'control_examples':4000,'mixture_examples':4000,'approximation':'User-approved synthetic self-contained code-review/refactoring/test-writing task variants as proxy for agent specialization; not an interactive tool environment or exact publisher mixture. Regex domain selection, not publisher labels. Ambiguous frontend/backend matches excluded.','source_preprocessing':'instruction.strip + newline + input.strip when nonempty; source answer withheld from model inputs. Deviates from source optional Alpaca text wrapper to preserve NanoCoder chat contract.','target_prompt_contract':SYSTEM+'; pinned adapter template enable_thinking=False','train_cap':16384,'eval_cap':2048,'seed':42,'heldout':'32 prompts per proxy domain reserved before training; exact prompt hashes disjoint from all18016 historical NanoCoder mapper-training prompts and original evaluation','quality':'No source-answer verifier or coding-accuracy claim; exact active-target token references only','manual_review_required':True})
if __name__=='__main__':main()
