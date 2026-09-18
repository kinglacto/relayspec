from pathlib import Path
import json,hashlib,shutil
r=Path('/tmp/aryama.murthy');o=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit');o.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x)+'\n')
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
report={}
for pair,files,rev in [('T1',sorted((r/'transfer-reproduction-20260907/work/common/rollouts/train').glob('*.jsonl')),'b968826d9c46dd6066d109eabc6255188de91218'),('T3',sorted((r/'relayspec-auf-20260911/main-l3-n4096').glob('part-*/train.json')),'006f5dcd1393c3add266de40994ba96225e9689d')]:
 rows=[];raw=[];seen=set()
 for p in files:
  items=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.suffix=='.jsonl' else json.loads(p.read_text());raw.append({'path':str(p),'sha256':sha(p),'rows':len(items)})
  for x in items:
   ids=x['prompt_token_ids']+x['output_ids'];ident=x['group_id'];assert ident not in seen;seen.add(ident)
   target=o/pair/'tokens'/f'{ident}.json';put(target,{'full_ids':ids,'prompt_length':len(x['prompt_token_ids'])})
   rows.append({'id':ident,'token_hash':digest(ids),'tokens_file':str(target),'source_row_id':x['row_id'],'length':len(ids),'response_length':len(x['output_ids'])})
 put(o/pair/'cohort.json',{'target_revision':rev,'rows':rows,'raw_sources':raw})
 report[pair]={'rows':len(rows),'max_length':max(x['length'] for x in rows),'max_response':max(x['response_length'] for x in rows),'first_lengths':[x['length'] for x in rows[:8]]}
 # Training-only representatives: shortest eligible, median, near cap, max; no confirmation-set exposure.
 eligible=sorted([x for x in rows if x['response_length']>=2],key=lambda x:x['length']);indices=[0,1,len(eligible)//4,len(eligible)//2,3*len(eligible)//4,len(eligible)-3,len(eligible)-2,len(eligible)-1];sample=[eligible[i] for i in indices]
 put(o/pair/'preflight_cohort.json',{'target_revision':rev,'rows':sample,'raw_sources':raw,'preflight_only':True})
for task in ['math','gsm','code','chat']:
 for split in ['confirmation','development','warmup']:
  p=r/'relayspec-auf-20260911/workloads-20260911'/task/(split+'.jsonl');shutil.copyfile(p,o/(task+'_'+split+'.jsonl'))
shutil.copyfile(r/'relayspec-auf-20260911/workloads-20260911/provenance.json',o/'eval_provenance.json')
# Read small source contracts, never change originals.
source=r/'yashas-handoff-20260912/control/outputs/source-31354-0/experiments/auf_vllm'
for n in ['llama_pilot_data.py','capture_runtime.py','prepare_family_benchmark.py','family_benchmark.py','prepare_benchmark.py','pilot_data.py','family_preflight.py']:
 p=source/n
 if p.exists():shutil.copyfile(p,o/n)
# Summarize saved generation metadata to identify a genuine base-Qwen4B cohort.
metas=[]
for collection in ['relayspec-auf-20260911','handoff-transfer-20260911']:
 for p in (r/collection).glob('**/train-generation.json'):
  if len(p.relative_to(r/collection).parts)>6:continue
  d=json.loads(p.read_text());metas.append({'path':str(p),'teacher':d.get('teacher'),'revision':d.get('revision'),'records':d.get('records'),'adapters':d.get('target_adapters')})
put(o/'generation_inventory.json',metas);put(o/'summary.json',report)
print(json.dumps(report));print('metadata records',len(metas))
