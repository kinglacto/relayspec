"""Reuse the pinned standalone benchmark and its exact active-target references."""
import argparse,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'dflash_auf32_20260912'
sys.path.insert(0,str(SOURCE))
import runtime as rt
import benchmark_safe_r3 as b
sys.path.insert(0,str(HERE.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
from probes import digest,put
p=argparse.ArgumentParser();p.add_argument('--export',required=True);p.add_argument('--tag',required=True);p.add_argument('--gate',action='store_true');a=p.parse_args()
export=Path(a.export).resolve();domain=rt.DOMAIN
fingerprint=digest(export/'model.safetensors')
validation=json.loads((export/'export_validation.json').read_text());assert validation['passed'] and validation['sha256']==fingerprint
if (export/'hook.pt').exists():
 hook_validation=json.loads((export/'runtime_validation.json').read_text())
 assert hook_validation['numerical_pass'] and hook_validation['cuda_graph_pass'] and hook_validation['export_sha256']==fingerprint
gate=HERE/'validation'/f'{domain}_{a.tag}.json'
if not a.gate:
 evidence=json.loads(gate.read_text());assert evidence['export_sha256']==fingerprint and evidence['passed']
rows=json.loads((SOURCE/'setup'/f'{domain}_eval.json').read_text());refs={x['group_id']:x for x in json.loads((SOURCE/'setup'/f'{domain}_references.json').read_text())}
if a.gate:
 ids=json.loads((SOURCE/'setup'/f'{domain}_gate_ids.json').read_text());rows=[x for x in rows if x['group_id'] in ids]
assert rows
if (export/'hook.pt').exists():os.environ['SD_FIVEW_HOOK']=str(export/'hook.pt')
else:os.environ.pop('SD_FIVEW_HOOK',None)
# Add an untimed target-logit verifier audit to every optimized probe gate.
import vllm
llm0=vllm.LLM
def hooked(**kw):
 if os.environ.get('SD_FIVEW_HOOK'):kw['worker_extension_cls']='probe_worker.ProbeWorker'
 e=llm0(**kw)
 if a.gate and os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized':
  e.collective_rpc('sd_enable_verifier_audit',args=(str(gate.with_suffix('.greedy.jsonl')),))
 return e
vllm.LLM=hooked
b.R=HERE;b.llm=lambda *args,**kw:rt.llm(*args,**{**kw,'draft':export});b.request=rt.request;b.rows=lambda split:rows if split=='eval' else json.loads((SOURCE/'setup'/f'{domain}_train.json').read_text())
original=b.put
seen=set()
def audit(path,value):
 value.update(performance_profile=os.environ.get('SD_PERFORMANCE_PROFILE'),compilation_mode=3 if os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized' else 0,batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT')=='1',async_scheduling='backend-selected',cudagraph_mode='backend-selected')
 value['reference_agreement']=[{'group_id':x['group_id'],'exact':(x['output_ids'],x['finish_reason'])==(refs[x['group_id']]['output_ids'],refs[x['group_id']]['finish_reason'])} for x in value.get('rows',[])]
 original(path,value) # Preserve raw output even on disagreement.
 for x in value.get('rows',[]):
  y=refs[x['group_id']]
  if os.environ.get('SD_PERFORMANCE_PROFILE')!='optimized':assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason']),('QUARANTINE',x['group_id'])
  seen.add(x['group_id'])
b.put=audit
a.side='mapped';a.tag_name=a.tag;a.tag='full';a.results_tag=f'{domain}_{a.tag_name}'+('_gate' if a.gate else '');a.model_tag=None;a.count=len(rows);a.cap=8192 if domain=='kicad' else 2048;a.worker=0;a.workers=1
b.bench(a)
assert seen=={x['group_id'] for x in rows},'Incomplete benchmark output'
if a.gate and os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized':
 audits=[json.loads(x) for x in gate.with_suffix('.greedy.jsonl').read_text().splitlines()];assert audits and all(x['passed'] for x in audits)
if a.gate:put(gate,{'passed':True,'export_sha256':fingerprint,'prompt_ids':list(seen),'contract':'production profile: independent target-greedy audit and recorded numerical reference differences; runtime hook still requires numerical audit; full run requires manual release'})
