from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--gate',action='store_true');p.add_argument('--final',action='store_true');p.add_argument('--variant',choices=['native','mapped'],required=True);a=p.parse_args()
data=json.loads((R/'setup/eval.json').read_text());refs={x['group_id']:x for x in json.loads((R/'setup/references.json').read_text())['rows']}
if a.gate:data=[x for x in data if x['group_id'] in json.loads((R/'setup/gate_ids.json').read_text())]
def engine(*args,**kw):
 if a.variant=='mapped':kw['draft']=R/'exports'/('check' if a.gate and not a.final else 'full')/'fusion_r56'
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:data if split=='eval' else json.loads((R/'setup/train.json').read_text())
original=b.put
def audit(path,value):
 original(path,value)
 for x in value.get('rows',[]):
  y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason']),x['group_id']
b.put=audit
a.side=a.variant;a.tag='full';a.results_tag=(('final_gate_' if a.final else 'gate_') if a.gate else '')+a.variant;a.model_tag=None;a.count=len(data);a.cap=2048;a.workers=1 if a.gate else 4
b.bench(a)
