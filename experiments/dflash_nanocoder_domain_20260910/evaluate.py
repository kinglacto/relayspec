from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--suite',choices=['control','mixture'],required=True);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--gate',action='store_true');a=p.parse_args()
models={'native':None,'prior':R/'exports/prior/fusion_r56'}
for d in ['control','mixture']:
 for k in ['fusion_r56','draft_r32']:models[d+'_'+k]=R/'exports'/d/k
if a.gate:
 for k in ['fusion_r56','draft_r32']:models['gate_'+k]=R/'exports/gate'/k
assert a.variant in models
ref=json.loads((R/'setup'/f'{a.suite}_references.json').read_text())['rows'];refs={x['group_id']:x for x in ref}
data=json.loads((R/'setup'/f'{a.suite}_eval.json').read_text())
if a.gate:
 selected=json.loads((R/'setup/eval_gate_ids.json').read_text())[a.suite];data=[x for x in data if x['group_id'] in selected]
def engine(*args,**kw):
 if a.variant!='native':kw['draft']=models[a.variant]
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:data if split=='eval' else json.loads((R/'setup'/f'{a.suite}_train.json').read_text())
original=b.put
def audit(path,value):
 original(path,value)
 if value.get('rows'):
  x=value['rows'][-1];y=refs[x['group_id']]
  assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason']),('Target disagreement',x['group_id'])
b.put=audit
a.side='native' if a.variant=='native' else 'mapped';a.tag=a.suite;a.results_tag=('gate_' if a.gate else '')+a.suite+'_'+a.variant;a.model_tag=None;a.count=len(data);a.cap=2048
b.bench(a)
