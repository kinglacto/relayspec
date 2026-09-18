"""Same audited vLLM standalone timing/acceptance contract for every interface."""
from runtime import *
import argparse,sys
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--tag');p.add_argument('--count',type=int,default=128);p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--gate',action='store_true');a=p.parse_args()
def engine(*args,**kw):
 if a.variant not in ['ar','native']:kw['draft']=R/'exports'/a.variant
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request
b.rows=lambda split:json.loads((R/'setup'/('eval_gate.json' if a.gate and split=='eval' else 'eval.json' if split=='eval' else 'tail_train.json')).read_text())
from verify import agrees
references={x['group_id']:x for x in json.loads((R/'setup/reference_ar.json').read_text())['rows']}
original_put=b.put
def audited_put(path,value):
 original_put(path,value)  # Preserve raw evidence before stopping on a discrepancy.
 if value.get('rows'):
  row=value['rows'][-1]
  if not agrees(references[row['group_id']],row):
   put(R/'validation'/('disagreement_'+a.variant+'_'+str(a.worker)+'.json'),{'variant':a.variant,'group_id':row['group_id'],'raw_path':str(path),'quarantined':True})
   raise AssertionError('Output differs from the fixed adapted target; measurement quarantined')
b.put=audited_put
a.side=a.variant if a.variant in ['ar','native'] else 'mapped';a.tag=a.tag or a.variant;a.results_tag=a.tag;b.bench(a)
